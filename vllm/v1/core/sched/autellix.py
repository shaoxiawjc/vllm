# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.request import Request

AUTELLIX_POLICIES = {"autellix", "mlfq", "plas", "atlas"}


@dataclass(frozen=True)
class AutellixQueueConfig:
    bounds: tuple[int, ...] = (0, 64, 128, 256, 512, 1024)
    quanta: tuple[int, ...] = (64, 64, 128, 256, 512, 1024)
    anti_starvation_beta: float = 16.0

    @property
    def num_queues(self) -> int:
        return len(self.quanta)

    def queue_for_priority(self, priority: int) -> int:
        index = 0
        for bound in self.bounds[1:]:
            if priority < bound:
                return index
            index += 1
        return min(index, self.num_queues - 1)


@dataclass
class AutellixThreadRecord:
    thread_id: str
    service_time: int = 0
    active_call_ids: set[str] = field(default_factory=set)


@dataclass
class AutellixProcessRecord:
    program_id: str
    service_time: int = 0
    waiting_time: int = 0
    critical_path_service: int = 0
    engine_id: int | None = None
    threads: dict[str, AutellixThreadRecord] = field(default_factory=dict)
    completed_calls: set[str] = field(default_factory=set)
    completed_path_service: dict[str, int] = field(default_factory=dict)
    most_recent_arrival: float | None = None
    most_recent_completion: float | None = None


class AutellixProcessTable:
    def __init__(self, config: AutellixQueueConfig | None = None) -> None:
        self.config = config or AutellixQueueConfig()
        self.records: dict[str, AutellixProcessRecord] = {}

    def ensure_record(self, request: Request) -> AutellixProcessRecord:
        record = self.records.setdefault(
            request.autellix_program_id,
            AutellixProcessRecord(program_id=request.autellix_program_id),
        )
        if request.autellix_engine_id is not None:
            record.engine_id = request.autellix_engine_id
        return record

    def on_call_ready(self, request: Request, now: float) -> None:
        record = self.ensure_record(request)
        if getattr(request, "autellix_ready_recorded", False):
            return
        record.most_recent_arrival = now
        thread = record.threads.setdefault(
            request.autellix_thread_id,
            AutellixThreadRecord(thread_id=request.autellix_thread_id),
        )
        thread.active_call_ids.add(request.autellix_call_id)
        request.autellix_ready_recorded = True

    def add_waiting(self, requests: Iterable[Request], steps: int = 1) -> None:
        seen_programs: set[str] = set()
        for request in requests:
            if request.is_finished() or request.status.name == "RUNNING":
                continue
            request.autellix_scheduler_wait_steps = (
                getattr(request, "autellix_scheduler_wait_steps", 0) + steps
            )
            program_id = request.autellix_program_id
            if program_id in seen_programs:
                continue
            record = self.ensure_record(request)
            record.waiting_time += steps
            seen_programs.add(program_id)

    def completed_parent_path_service(self, request: Request) -> int:
        if not request.autellix_parent_call_ids:
            return 0
        record = self.ensure_record(request)
        return max(
            record.completed_path_service[parent]
            for parent in request.autellix_parent_call_ids
        )

    def effective_policy(self, request: Request, scheduler_policy: str) -> str:
        request_policy = getattr(request, "autellix_policy", None)
        if scheduler_policy == "autellix" and request_policy in AUTELLIX_POLICIES:
            return "plas" if request_policy == "autellix" else request_policy
        if scheduler_policy in {"mlfq", "plas", "atlas"}:
            return scheduler_policy
        return "plas"

    def initial_priority(self, request: Request, scheduler_policy: str) -> int:
        policy = self.effective_policy(request, scheduler_policy)
        record = self.ensure_record(request)
        if policy == "mlfq":
            return 0
        if policy == "plas":
            return record.service_time
        if policy == "atlas":
            if request.autellix_parent_call_ids:
                try:
                    return self.completed_parent_path_service(request)
                except KeyError:
                    return record.critical_path_service
            return record.critical_path_service
        return record.service_time

    def assign_initial_queue(self, request: Request, scheduler_policy: str) -> None:
        priority = self.initial_priority(request, scheduler_policy)
        queue_index = self.config.queue_for_priority(priority)
        request.autellix_inherited_priority = priority
        request.autellix_queue_index = queue_index
        request.autellix_quantum_left = self.config.quanta[queue_index]
        request.priority = queue_index

    def on_scheduled(self, request: Request, scheduled_tokens: int) -> None:
        if scheduled_tokens <= 0:
            return
        request.autellix_scheduler_service_steps = (
            getattr(request, "autellix_scheduler_service_steps", 0)
            + scheduled_tokens
        )
        request.autellix_quantum_left = (
            getattr(request, "autellix_quantum_left", self.config.quanta[0])
            - scheduled_tokens
        )

    def on_step_end(self, running: Iterable[Request]) -> bool:
        changed = False
        for request in running:
            if request.is_finished():
                continue
            queue_index = max(
                0,
                min(
                    int(getattr(request, "autellix_queue_index", 0)),
                    self.config.num_queues - 1,
                ),
            )
            if self._starved(request):
                queue_index = 0
                request.autellix_scheduler_wait_steps = 0
                request.autellix_scheduler_service_steps = 0
                request.autellix_quantum_left = self.config.quanta[0]
                changed = True
            elif getattr(request, "autellix_quantum_left", self.config.quanta[0]) <= 0:
                queue_index = min(queue_index + 1, self.config.num_queues - 1)
                request.autellix_quantum_left = self.config.quanta[queue_index]
                changed = True
            request.autellix_queue_index = queue_index
            request.priority = queue_index
        return changed

    def on_call_finished(self, request: Request, now: float) -> None:
        if getattr(request, "autellix_finished_recorded", False):
            return
        record = self.ensure_record(request)
        service_steps = max(
            1,
            int(getattr(request, "autellix_scheduler_service_steps", 0)),
            int(getattr(request, "num_output_tokens", 0)),
        )
        record.service_time += service_steps
        record.completed_calls.add(request.autellix_call_id)
        record.most_recent_completion = now

        parent_path = 0
        if request.autellix_parent_call_ids:
            parent_path = max(
                (
                    record.completed_path_service.get(parent, 0)
                    for parent in request.autellix_parent_call_ids
                ),
                default=0,
            )
        own_path = parent_path + service_steps
        record.completed_path_service[request.autellix_call_id] = own_path
        record.critical_path_service = max(record.critical_path_service, own_path)

        thread = record.threads.setdefault(
            request.autellix_thread_id,
            AutellixThreadRecord(thread_id=request.autellix_thread_id),
        )
        thread.service_time += service_steps
        thread.active_call_ids.discard(request.autellix_call_id)
        request.autellix_finished_recorded = True

    def _starved(self, request: Request) -> bool:
        record = self.ensure_record(request)
        service = record.service_time + getattr(
            request, "autellix_scheduler_service_steps", 0
        )
        wait = record.waiting_time + getattr(
            request, "autellix_scheduler_wait_steps", 0
        )
        return service > 0 and wait / service >= self.config.anti_starvation_beta

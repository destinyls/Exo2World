"""Opt-in, one warmed update profiler; never a throughput measurement."""

import json
from contextlib import contextmanager


def summarize_events(events):
    rows = []
    for event in events:
        rows.append(dict(
            operator=event.key, calls=int(event.count), shapes=event.input_shapes,
            self_cpu_us=float(event.self_cpu_time_total),
            self_device_us=float(getattr(event, "self_device_time_total",
                                         getattr(event, "self_cuda_time_total", 0.))),
            cpu_total_us=float(event.cpu_time_total),
            device_total_us=float(getattr(event, "device_time_total",
                                          getattr(event, "cuda_time_total", 0.)))))
    return dict(throughput_usable=False, scope="rank0 warmed update 4; diagnostic profiler overhead",
                operator_groups=len(rows),
                self_cpu_us=sum(row["self_cpu_us"] for row in rows),
                self_device_us=sum(row["self_device_us"] for row in rows),
                top_cpu=sorted(rows, key=lambda row: row["self_cpu_us"], reverse=True)[:40],
                top_device=sorted(rows, key=lambda row: row["self_device_us"], reverse=True)[:40])


@contextmanager
def profile_update(enabled, output):
    if not enabled:
        yield None
        return
    import torch

    if output.exists():
        raise FileExistsError(output)

    def save(profiler):
        summary = summarize_events(profiler.key_averages(group_by_input_shape=True))
        with output.open("x") as stream:
            json.dump(summary, stream, indent=2)

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        schedule=torch.profiler.schedule(wait=2, warmup=1, active=1, repeat=1),
        record_shapes=True, on_trace_ready=save,
    ) as profiler:
        yield profiler

import json
from collections import deque
from pathlib import Path


ROOT = Path(
    "/workspace/week6-batching"
)

RESULTS = ROOT / "results"

RESULTS.mkdir(exist_ok=True)


REQUESTS = [
    {"id": "A", "tokens": 20},
    {"id": "B", "tokens": 100},
    {"id": "C", "tokens": 500},
    {"id": "D", "tokens": 1000},

    {"id": "E", "tokens": 40},
    {"id": "F", "tokens": 80},
    {"id": "G", "tokens": 200},
    {"id": "H", "tokens": 300},
]


SLOTS = 4


# ==================================================
# STATIC BATCHING SIMULATION
# ==================================================

static_batches = [
    REQUESTS[i:i + SLOTS]
    for i in range(
        0,
        len(REQUESTS),
        SLOTS,
    )
]


static_total_slots = 0
static_useful_tokens = 0
static_steps = 0


static_details = []


for batch_index, batch in enumerate(
    static_batches
):

    longest = max(
        req["tokens"]
        for req in batch
    )

    slots = (
        len(batch)
        * longest
    )

    useful = sum(
        req["tokens"]
        for req in batch
    )

    wasted = (
        slots
        - useful
    )


    static_total_slots += slots
    static_useful_tokens += useful
    static_steps += longest


    static_details.append({
        "batch_index":
            batch_index,

        "requests":
            [
                req["id"]
                for req in batch
            ],

        "longest_request":
            longest,

        "compute_slots":
            slots,

        "useful_tokens":
            useful,

        "wasted_slots":
            wasted,
    })


# ==================================================
# CONTINUOUS BATCHING SIMULATION
# ==================================================

waiting = deque(
    {
        "id": req["id"],
        "remaining": req["tokens"],
        "original": req["tokens"],
    }
    for req in REQUESTS
)


active = []


while (
    waiting
    and
    len(active) < SLOTS
):

    active.append(
        waiting.popleft()
    )


step = 0
continuous_compute_slots = 0
continuous_useful_tokens = 0

events = []


while active:

    step += 1


    # Every ACTIVE request gets
    # one decode token this step.
    continuous_compute_slots += len(
        active
    )

    continuous_useful_tokens += len(
        active
    )


    for req in active:

        req["remaining"] -= 1


    completed = [
        req
        for req in active
        if req["remaining"] == 0
    ]


    if completed:

        for req in completed:

            events.append({
                "step":
                    step,

                "event":
                    "completed",

                "request":
                    req["id"],
            })


        active = [
            req
            for req in active
            if req["remaining"] > 0
        ]


        while (
            waiting
            and
            len(active) < SLOTS
        ):

            new_req = (
                waiting.popleft()
            )

            active.append(
                new_req
            )

            events.append({
                "step":
                    step,

                "event":
                    "admitted",

                "request":
                    new_req["id"],
            })


continuous_steps = step


result = {
    "requests":
        REQUESTS,

    "slots":
        SLOTS,

    "static": {
        "total_scheduler_steps":
            static_steps,

        "compute_slots":
            static_total_slots,

        "useful_tokens":
            static_useful_tokens,

        "wasted_slots":
            (
                static_total_slots
                - static_useful_tokens
            ),

        "slot_utilization":
            (
                static_useful_tokens
                / static_total_slots
            ),

        "batches":
            static_details,
    },

    "continuous": {
        "total_scheduler_steps":
            continuous_steps,

        "compute_slots":
            continuous_compute_slots,

        "useful_tokens":
            continuous_useful_tokens,

        "wasted_slots":
            (
                continuous_compute_slots
                - continuous_useful_tokens
            ),

        "slot_utilization":
            (
                continuous_useful_tokens
                / continuous_compute_slots
            ),

        "events":
            events,
    },
}


with open(
    RESULTS
    / "scheduler_simulation.json",
    "w",
) as f:

    json.dump(
        result,
        f,
        indent=2,
    )


print(
    json.dumps(
        result,
        indent=2,
    )
)

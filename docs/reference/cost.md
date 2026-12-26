# Cost

The hardware of the runs, how many GPU-hours they took, the two ways those hours are counted, and the 2018 network
scored on two backends.

## Hardware

Each run had one NVIDIA L4 (24 GB) to itself, with 8 virtual CPUs, 32 GB of RAM and a 200 GB disk, on Ubuntu 22.04 with
driver 580. A search spread its 20 runs over up to four such machines. The job drivers and the proposer ran on a
separate machine without a GPU.

## Time per run

| what | training time |
|---|---|
| a search candidate | 20 minutes |
| the final of a search, and each later run | 2 hours |
| the 2018 network | 24,000 seconds, 6.7 hours |

The budget is wall-clock time, so a different card trains for a different number of steps. `ladder_throughput.csv` has
the steps, images per second and passes over the data of the 2-hour runs of the searched networks, the encoders and the
regression heads.

## Two readings of cost

* Recorded hours are the seconds of training, search and scoring in the records of a job. Set-up and idle time are
  not in them.
* Machine hours are the time the cloud machines were up, from each start to each stop, with set-up, downloads and
  idle time.

In `ladder_cost.csv` they are `run_recorded_gpu_hours` and `run_vm_hours` for the run behind the predictions, and
`total_recorded_gpu_hours` and `total_vm_hours` with everything that led to it, such as the search. For the later runs
the machine hours are those of the run's step in the queue. A cell is empty where the records can't separate the cost,
for example when machines were passed from job to job. The two readings measure different things and can't be added.

## Recorded hours per group

From `ladder_cost_summary.csv`, for the baseline, the file searches, the encoders and the first nine vision-language
models:

| group | recorded GPU-hours |
|---|---:|
| the 2018 network | 6.7 |
| the file searches, six jobs with their later runs | 91.8 |
| plain prompts, full-test pass | 28.7 |
| optimised prompts | 61.5 |
| searched prompt programs | 211.1 |
| fine-tuning, with the text-route search | 474.5 |

That is 874 hours in all. The recorded hours of the first round are in it, not the machine hours listed below. The text
route alone has 329.6 of them.

## Machine hours of the first round

The first comparison took 240.75 GPU-hours of machines. The repeated searches, the program and text-route searches and
the later runs came after it and are not in this table.

| job | GPU-hours of its machines | training time in its records (h) | search runs |
|---|---:|---:|---:|
| baseline | 12.46 | 6.67 | 0 |
| cnn-search | 19.28 | 8.43 | 20 |
| enc-dinov3 | 10.82 | 8.88 | 20 |
| enc-siglip2 | 14.24 | 8.88 | 20 |
| gemma4-e2b | 20.85 | 8.34 | 20 |
| lfm25-vl-16b | 15.43 | 8.67 | 20 |
| lfm25-vl-450m | 14.02 | 8.67 | 20 |
| qwen35-08b | 18.39 | 8.67 | 20 |
| qwen35-2b | 17.17 | 8.67 | 20 |
| qwen35-4b | 20.04 | 8.34 | 20 |
| qwen35-9b | 17.73 | 8.34 | 20 |
| smolvlm-256m | 15.14 | 8.67 | 20 |
| smolvlm2-22b | 20.22 | 8.00 | 20 |
| tf-search | 16.27 | 8.59 | 20 |
| [the first reruns](experiments.md#second-runs) | 5.20 | | |
| set-up and smoke runs | 3.48 | | |
| all of the above | 240.75 | 117.81 | |

The machine hours count from start to stop. A machine handed from one job to another counts for the job it was working
for. `job_vm_hours` in `approaches.csv` counts it under the job that created it instead, so single jobs differ and the
totals agree (232.06 for the 14 jobs). The training time adds up the seconds of the search runs and the final. The two
encoders also have their frozen probe in it, the baseline its single run, and `qwen35-08b` only the first start.

## Text-route finals

`final_cost.json` in the job folders has the measured seconds of each step of a text-route final. For a pass that was
split over several GPUs that is the wall time of the longest part; the parts are in `final/final_test/split_parts.json`.

## LFM3-VL-2B

LFM3-VL-2B took 190.8 GPU-hours of machines running, one L4 each. The search for a prompt program and its scoring
(step 3) took 32.9, and the text route (step 5) took 67.4. `lfm3_gpu_hours.csv` has every step.

Of the 67.4, 17.5 and 1.8 hours went into two starts of the full-test pass that were lost. The machine driving it froze
once and was reset once. The first of them kept two smaller passes.

## The baseline on two backends

`baseline/train.py` is backend-neutral Keras 3. The recorded run used PyTorch (`pixi run --frozen -e vlm
baseline-recorded`). The default here is JAX (`pixi run --frozen -e jax baseline`). It was trained once and its weights
were scored on both backends, on the first 300 validation galaxies. The table gives the root mean square error (RMSE),
where lower is better:

| scoring | JAX | PyTorch |
|---|---:|---:|
| dropout off | 0.202379 | 0.202382 |
| mean of 50 passes with dropout | 0.2025 | 0.2026 |

`baseline-rescore` (`-e vlm`) and `baseline-rescore-jax` (`-e jax`) score saved weights, with or without new batch-norm
statistics.

The vision-language models run on PyTorch and the encoders on Keras with JAX, so those two differ in framework as well
as in model. `models.csv` names the framework per job. LFM3-VL-2B is not in that table; it is PyTorch too, and its
details are in `results/protocol_lfm3.md` and `results/jobs/lfm3-vl-2b/final/record.json`.

Next to this page: [the weights](weights.md) that came out of these hours, and [the experiments](experiments.md).

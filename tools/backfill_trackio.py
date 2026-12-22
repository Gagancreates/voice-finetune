"""Push a finished run's TensorBoard losses and eval scores to the private Trackio dashboard.

    python tools/backfill_trackio.py outputs/runs/run1 run1
"""
import glob, json, re, sys
import trackio
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

SPACE = "Eunice-Labs/voice-finetune-dashboard"
run_dir, tag = sys.argv[1], sys.argv[2]
scores = json.load(open(f"{run_dir}/scores.json"))
rows = scores if isinstance(scores, list) else [dict(system=k, **v) for k, v in scores.items()]

for d in sorted(glob.glob(f"{run_dir}/lora_*")):
    size = d.rsplit("_", 1)[1]
    run = trackio.init(project="voice-finetune", name=f"{tag}-lora_{size}", group=tag,
                       space_id=SPACE, private=True, auto_log_gpu=False, auto_log_cpu=False,
                       config={"run": tag, "minutes": size})
    by_step = {}
    for f in glob.glob(f"{d}/logs/events.*"):
        ea = EventAccumulator(f); ea.Reload()
        for k in ea.Tags()["scalars"]:
            for e in ea.Scalars(k):
                by_step.setdefault(e.step, {})[k] = e.value
    for r in rows:   # eval scores per checkpoint, with and without a reference clip
        m = re.fullmatch(rf"lora_{size}_s(\d+)(_ref)?", r["system"])
        if m:
            p = "eval_ref/" if m[2] else "eval_noref/"
            by_step.setdefault(int(m[1]), {}).update({p + "speaker_sim": r["similarity"], p + "wer": r["wer"],
                                                      p + "words_per_s": r["words_per_s"]})
    for step in sorted(by_step):
        trackio.log(by_step[step], step=step)
    trackio.finish()

base = {r["system"]: r for r in rows}
run = trackio.init(project="voice-finetune", name=f"{tag}-baselines", group=tag, space_id=SPACE,
                   private=True, auto_log_gpu=False, auto_log_cpu=False)
for i, s in enumerate(["real", "zeroshot_ref_text", "zeroshot_qwen", "zeroshot_zonos"]):
    if s in base:
        trackio.log({f"{s}/speaker_sim": base[s]["similarity"], f"{s}/wer": base[s]["wer"],
                     f"{s}/words_per_s": base[s]["words_per_s"]}, step=0)
trackio.finish()
print("dashboard:", f"https://huggingface.co/spaces/{SPACE}")

from helpers import RESULTS, UPSTREAM, load_config, load_model, run_patient, save_patient

MODELS = UPSTREAM / "pre-trained-model" / "Siena-pt-models"
SCALE = 1.0   # volts
OUT = RESULTS / "released"


def main():
    cfg = load_config()
    for pt in cfg["patients"]:
        print(f"\n=== {pt} ===")
        model = load_model(MODELS / f"model_{pt[2:]}.pt")
        results, per_file = run_patient(cfg["siena_dir"], pt, model, SCALE)
        save_patient(OUT / pt, results, per_file)
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
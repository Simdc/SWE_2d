from workflow import run_pipeline
import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="Run the SWE_2D simulation pipeline.")
    parser.add_argument(
        "--solver",
        choices=["hll_fv", "fft"],
        default="hll_fv",
        help="Choose the solver technique: HLL finite-volume or FFT-based spectral solver.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(solver_type=args.solver)

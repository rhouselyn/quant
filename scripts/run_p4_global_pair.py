"""Queue the P4 global-pair control using its own immutable source snapshot."""
import argparse
from pathlib import Path
import run_p6_global_pair as batch


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');args=parser.parse_args()
    batch.VARIANT='P4'
    batch.OUT=batch.ROOT/'outputs/p4_global_pair_v1'
    batch.FROZEN=batch.OUT/'frozen_source'
    batch.DEPENDENCY=batch.ROOT/'outputs/p6_global_pair_v1/report/complete.json'
    batch.ENTRYPOINT=Path(__file__).resolve()
    batch.entry(args.run)

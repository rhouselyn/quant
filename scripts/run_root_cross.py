"""Repeat the controlled assignment experiment with independent ROOT instead of SQUARE."""
from pathlib import Path
from run_seed_cross import execute,ROOT

if __name__=='__main__':
    execute(Path(__file__),ROOT/'docs/research_20261214_root_cross_protocol.md',root_only=True)

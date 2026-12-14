"""Frozen end-to-end portfolio trial, conditional on upstream independent replacement."""
from pathlib import Path

from independent_study import main


if __name__=='__main__':
    main(Path(__file__),matched=False)

"""Reconcile all five disagreement accounts on the 302-week calendar."""
from pathlib import Path
from range_accounts import main

if __name__=='__main__':
    main(Path(__file__),302)

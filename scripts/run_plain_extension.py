"""Supplemental plain accounting on an already verified 302-week calendar."""
from pathlib import Path
from supplement_accounts import main

if __name__=='__main__':
    main(Path(__file__),'plain',302)

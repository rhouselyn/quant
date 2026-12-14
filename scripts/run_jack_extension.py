"""Audit JACK on the 302-week signed calendar."""
from pathlib import Path
from jack_accounts import main

if __name__=='__main__':
    main(Path(__file__),302)

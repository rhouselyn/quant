"""Conditional share locates with missing shorts kept in cash."""
from pathlib import Path
from stock_supply import main

if __name__=='__main__':
    main(Path(__file__),'range')

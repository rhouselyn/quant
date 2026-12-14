"""Reprice only the independently locked FLOWSP account."""
from pathlib import Path

import supplement_accounts as accounts

if __name__=='__main__':
    accounts.SERIES['flow'] = ('liquid_six', ('FLOWSP',))
    accounts.main(Path(__file__), 'flow', 303)

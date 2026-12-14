"""Single short sleeve on the signed 303-week calendar."""
from pathlib import Path

import supplement_accounts as accounts

if __name__=='__main__':
    accounts.SERIES['lite'] = ('lite_guard', ('PLAIN6',))
    accounts.main(Path(__file__), 'lite', 303)

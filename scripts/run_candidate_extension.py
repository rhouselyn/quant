"""Offline revaluation of the frozen 302-week book."""
from pathlib import Path
import continuation_audit

if __name__=='__main__':
    continuation_audit.main(Path(__file__),302)

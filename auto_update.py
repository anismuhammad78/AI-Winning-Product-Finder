"""Command-line refresh, suitable for local execution and GitHub Actions."""
import argparse
import json
from pathlib import Path
import pandas as pd
from src import pipeline as p


def scheduled_due(today):
    # Fixed three-day cadence: failures do not trigger extra daily API calls.
    return (today.date().toordinal() % 3) == 0


def retrain_due(today):
    try:
        state=json.loads(p.STATE_FILE.read_text())
        entries=state['models']
        return any(not entries.get(c,{}).get('trained_on') or
                   (today-pd.Timestamp(entries[c]['trained_on'])).days>=30
                   for c in p.EXPECTED_COUNTS)
    except (OSError, ValueError, KeyError, TypeError):
        return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state-dir', default=str(p.BASE_DIR))
    parser.add_argument('--mode', choices=['api','cached'], default='api')
    parser.add_argument('--scheduled', action='store_true')
    parser.add_argument('--retrain', action='store_true')
    parser.add_argument('--compact', action='store_true', help='Keep only deployable state; use on GitHub, never original Drive.')
    args=parser.parse_args()
    p.configure(args.state_dir)
    today=p.pk_today()
    if args.scheduled and not scheduled_due(today):
        print('Daily health check: no market refresh scheduled today.')
        try:
            data,_=p.read_predictions()
            print('Last refresh:',data.Refreshed_At.max(), '| forecast end:',data.Forecast_End.max())
        except RuntimeError:
            print('No forecast yet. Run the workflow manually to initialize.')
        return
    if args.scheduled and p.STATE_FILE.exists():
        state=json.loads(p.STATE_FILE.read_text())
        if state.get('data_collected_on')==str(today.date()):
            print('Already refreshed today; no API requests.'); return
    p.refresh_project(args.mode,args.retrain or (args.mode=='api' and retrain_due(today)))
    if args.compact:
        from export_state import compact_in_place
        compact_in_place(p.BASE_DIR)

if __name__=='__main__':
    main()

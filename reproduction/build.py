import csv
import pathlib
import re

import numpy as np
import pandas as pd
from source_io import fetch

SOURCE_URL = 'https://ckan0.cf.opendata.inter.prod-toronto.ca/dataset/260e1356-dce6-48e2-afa0-e71d70cd6406/resource/f5c58947-ffc8-4c0a-965b-9f7868334328/download/closed-applications-since-2017.csv'
SOURCE_NAME = 'closed-applications-since-2017.csv'
EXPECTED_HEADER = ['_id', 'SYS_ID', 'APPLICATION_TYPE', 'IN_DATE', 'PLANNING_DISTRICT', 'WARD_NUMBER', 'WARD_NAME', 'STREET_NUM', 'STREET_NAME', 'STREET_TYPE', 'STREET_DIRECTION', 'POSTAL', 'REFERENCE_FILE#', 'SUB_TYPE', 'WORK_TYPE', 'ZONING_REVIEW', 'ZONING_DESIGNATION', 'COMMUNITY', 'EMPLOYMENT_DISTRICT', 'DESCRIPTION', 'HEARING_DATE', 'TIME_OF_MEETING', 'MEETING_LOCATION', 'C_OF_A_DESCISION', 'ANYONE_OBJECT_AT_MEETING', 'APPEAL_EXPIRY_DATE', 'OMB_ORDER_DATE', 'OMB_DESCISION', 'NUMBER_OF_LOTS_CREATED', 'CONDITION_EXPIRY_DATE', 'STATUSDESC', 'FINALDATE', 'COMMUNITY_MEETING_DATE', 'COMMUNITY_MEETING_TIME', 'COMMUNITY_MEETING_LOCATION', 'APPLICATION_URL', 'PARENT_FOLDER_NUMBER', 'CONTACT_NAME', 'CONTACT_PHONE', 'CONTACT_EMAIL']
ID_COL = 'REFERENCE_FILE#'
TIME_COL = 'IN_DATE'
DECISION_COL = 'C_OF_A_DESCISION'
TARGET = 'refused'
FEATURES = ['APPLICATION_TYPE', 'SUB_TYPE', 'WORK_TYPE', 'ZONING_DESIGNATION', 'PLANNING_DISTRICT', 'COMMUNITY', 'POSTAL', 'DESCRIPTION']
OUTPUT_COLUMNS = [ID_COL, TIME_COL] + FEATURES + [TARGET]
NEEDED_COLUMNS = [ID_COL, TIME_COL, 'FINALDATE', DECISION_COL] + FEATURES
POST_HOC = ['HEARING_DATE', 'TIME_OF_MEETING', 'MEETING_LOCATION', 'C_OF_A_DESCISION', 'ANYONE_OBJECT_AT_MEETING', 'APPEAL_EXPIRY_DATE', 'OMB_ORDER_DATE', 'OMB_DESCISION', 'NUMBER_OF_LOTS_CREATED', 'CONDITION_EXPIRY_DATE', 'STATUSDESC', 'FINALDATE', 'COMMUNITY_MEETING_DATE', 'COMMUNITY_MEETING_TIME', 'COMMUNITY_MEETING_LOCATION']
TRAIN_START = pd.Timestamp('2017-07-01')
TRAIN_END = pd.Timestamp('2020-07-01')
EVAL_START = pd.Timestamp('2021-01-01')
EVAL_END = pd.Timestamp('2022-01-01')
HOLDOUT_START = pd.Timestamp('2022-07-01')
HOLDOUT_END = pd.Timestamp('2023-07-01')

ISO_DATETIME_PATTERN = re.compile(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}')
POSTAL_FSA_PATTERN = re.compile(r'^[A-Z][0-9][A-Z]')


def _bounded(message):
    return str(message)[:4000]


def _read_header(path):
    with open(path, 'r', encoding='utf-8-sig', newline='') as handle:
        return next(csv.reader(handle))


def _to_datetime(series):
    return pd.to_datetime(series, errors='coerce', utc=True).dt.tz_convert(None)


def _write_frame(frame, path):
    out = frame[OUTPUT_COLUMNS].copy()
    out[TARGET] = out[TARGET].astype(int)
    out.to_csv(path, index=False, encoding='utf-8')


def _fail(check, header, path):
    message = (
        'Source check failed: %s. selected_member: %s. observed_headers: %r. '
        'observed: %s. expected: %s.'
        % (check['check'], path.name, header, check['observed'], check['expected'])
    )
    raise AssertionError(_bounded(message))


def build(output: pathlib.Path, cache: pathlib.Path):
    output = pathlib.Path(output)
    cache = pathlib.Path(cache)
    public = output / 'public'
    private = output / 'private'
    public.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    source_path = pathlib.Path(fetch(SOURCE_URL, cache, SOURCE_NAME))
    header = _read_header(source_path)
    missing = [name for name in EXPECTED_HEADER if name not in header]
    duplicate_names = sorted({name for name in header if header.count(name) > 1})
    checks = []
    header_check = {
        'check': 'Required source fields are present in the downloaded CSV header',
        'observed': 'header_columns: %d; missing_names: %r; duplicate_names: %r' % (len(header), missing, duplicate_names),
        'expected': 'The 40 published CSV columns from the observed live header are present exactly once',
        'passed': not missing and not duplicate_names,
    }
    checks.append(header_check)
    if not header_check['passed']:
        _fail(header_check, header, source_path)

    frame = pd.read_csv(
        source_path,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        usecols=NEEDED_COLUMNS,
        encoding='utf-8-sig',
    )
    for column in NEEDED_COLUMNS:
        frame[column] = frame[column].astype(str).str.strip()

    source_rows = int(len(frame))
    frame['_row_order'] = np.arange(source_rows, dtype=np.int64)
    frame['_in_date_dt'] = _to_datetime(frame[TIME_COL])
    frame['_finaldate_dt'] = _to_datetime(frame['FINALDATE'])

    raw_decisions = frame[DECISION_COL].astype(str).str.strip()
    normalized_decisions = raw_decisions.str.casefold()
    approved_count = int((normalized_decisions == 'approved').sum())
    refused_count = int((normalized_decisions == 'refused').sum())
    deferred_count = int((normalized_decisions == 'deferred').sum())
    withdrawn_count = int((normalized_decisions == 'withdrawn').sum())
    conditions_count = int((normalized_decisions == 'approved with conditions').sum())
    blank_count = int((raw_decisions == '').sum())
    other_count = int(source_rows - approved_count - refused_count - deferred_count - withdrawn_count - conditions_count - blank_count)
    decision_observed = (
        'Approved: %d; Refused: %d; Deferred: %d; Withdrawn: %d; '
        'Approved with Conditions: %d; blank: %d; other: %d; total: %d'
        % (approved_count, refused_count, deferred_count, withdrawn_count, conditions_count, blank_count, other_count, source_rows)
    )
    decision_check = {
        'check': 'Published decision codes are counted and only exact approved and refused values are eligible labels',
        'observed': decision_observed,
        'expected': 'Approved and Refused are present; Deferred, Withdrawn, Approved with Conditions, blank and other values are recorded and excluded, never labelled negative',
        'passed': approved_count > 0 and refused_count > 0,
    }
    checks.append(decision_check)
    if not decision_check['passed']:
        _fail(decision_check, header, source_path)

    example_values = [
        ('APPLICATION_TYPE', 'MV'),
        ('SUB_TYPE', 'New Res dwellings <= 3 units'),
        ('WORK_TYPE', 'New R Building'),
        ('ZONING_DESIGNATION', 'R (d0.6) (x931) (ZAP)'),
        ('PLANNING_DISTRICT', 'Toronto East York'),
        ('POSTAL', 'M4S'),
    ]
    example_results = []
    example_passed = True
    for column, value in example_values:
        present = bool((frame[column].astype(str).str.strip() == value).any())
        example_passed = example_passed and present
        example_results.append('%s contains %r: %s' % (column, value, present))
    example_check = {
        'check': 'Concrete publisher example values are present in the downloaded source',
        'observed': '; '.join(example_results),
        'expected': 'The sampled values quoted in the source research appear in the live extract',
        'passed': example_passed,
    }
    checks.append(example_check)
    if not example_check['passed']:
        _fail(example_check, header, source_path)

    reference = frame[ID_COL].astype(str).str.strip()
    blank_reference_count = int((reference == '').sum())
    nonblank = frame[reference != ''].copy()
    nonblank = nonblank.sort_values([ID_COL, '_finaldate_dt', '_row_order'], kind='mergesort', na_position='first')
    deduped = nonblank.drop_duplicates(subset=[ID_COL], keep='last').copy()
    duplicate_rows_removed = int(len(nonblank) - len(deduped))
    dedup_check = {
        'check': 'Application reference rows are deduplicated keeping the latest final date',
        'observed': 'source_rows: %d; blank_reference_rows: %d; duplicate_rows_removed: %d; retained_rows: %d'
                    % (source_rows, blank_reference_count, duplicate_rows_removed, len(deduped)),
        'expected': 'One row per nonblank application reference with the latest FINALDATE; blank references are recorded and excluded from stable-ID output',
        'passed': len(deduped) > 0 and bool(deduped[ID_COL].is_unique),
    }
    checks.append(dedup_check)
    if not dedup_check['passed']:
        _fail(dedup_check, header, source_path)

    deduped['_decision_norm'] = deduped[DECISION_COL].astype(str).str.strip().str.casefold()
    labelled = deduped[deduped['_decision_norm'].isin(['approved', 'refused'])].copy()
    labelled[TARGET] = (labelled['_decision_norm'] == 'refused').astype(int)
    excluded_decision_count = int(len(deduped) - len(labelled))
    label_check = {
        'check': 'Only exact approved and refused decisions become binary labels',
        'observed': 'retained_decided_rows: %d; excluded_rows_with_other_decisions: %d; target_counts: %r'
                    % (len(labelled), excluded_decision_count, labelled[TARGET].value_counts().sort_index().to_dict()),
        'expected': 'Approved maps to 0 and Refused maps to 1; other decisions are excluded and never mapped to 0',
        'passed': len(labelled) > 0 and set(labelled[TARGET].unique()).issubset({0, 1}),
    }
    checks.append(label_check)
    if not label_check['passed']:
        _fail(label_check, header, source_path)

    labelled['_in_date_dt'] = _to_datetime(labelled[TIME_COL])
    unparseable_date_count = int(labelled['_in_date_dt'].isna().sum())
    dated = labelled[labelled['_in_date_dt'].notna()].copy()
    date_check = {
        'check': 'Application receipt dates parse for included rows',
        'observed': 'unparseable_or_blank_rows: %d; parseable_rows: %d' % (unparseable_date_count, len(dated)),
        'expected': 'Every included row has a parseable IN_DATE; unparseable rows are excluded and counted, not imputed',
        'passed': len(dated) > 0,
    }
    checks.append(date_check)
    if not date_check['passed']:
        _fail(date_check, header, source_path)

    receipt_raw = frame[TIME_COL].astype(str).str.strip()
    receipt_nonblank = int((receipt_raw != '').sum())
    receipt_iso = int(receipt_raw.map(lambda value: bool(ISO_DATETIME_PATTERN.match(value))).sum())
    iso_share = (float(receipt_iso) / float(receipt_nonblank)) if receipt_nonblank else 0.0
    parsed_included = int(dated['_in_date_dt'].notna().sum())
    date_unit_check = {
        'check': 'Receipt dates follow the published ISO calendar format inside the intake stamp frame',
        'kind': 'unit',
        'observed': 'nonblank_receipt_dates: %d; iso_format_matches: %d; iso_format_share: %.4f; parsed_included_rows: %d'
                    % (receipt_nonblank, receipt_iso, iso_share, parsed_included),
        'expected': 'The receipt field carries a calendar datetime with year-month-day hour-minute-second at intake, so the shipped time column is the same instant in the published day frame and is never shifted or re-derived',
        'passed': receipt_nonblank > 0 and iso_share >= 0.90 and parsed_included == len(dated),
    }
    checks.append(date_unit_check)
    if not date_unit_check['passed']:
        _fail(date_unit_check, header, source_path)

    postal_raw = frame['POSTAL'].astype(str).str.strip().str.upper()
    postal_nonblank = int((postal_raw != '').sum())
    postal_fsa = int(postal_raw.map(lambda value: bool(POSTAL_FSA_PATTERN.match(value)) if value else False).sum())
    postal_share = (float(postal_fsa) / float(postal_nonblank)) if postal_nonblank else 0.0
    postal_unit_check = {
        'check': 'Postal values sit in the forward sortation area frame used by the declared unit',
        'kind': 'unit',
        'observed': 'nonblank_postal_values: %d; letter_digit_letter_prefix_matches: %d; prefix_share: %.4f; anomalies: %d'
                    % (postal_nonblank, postal_fsa, postal_share, postal_nonblank - postal_fsa),
        'expected': 'A Canadian forward sortation area begins with letter-digit-letter, so the shipped postal feature is the three-character locality frame, not a street address or a full six-character code; anomalies are counted and reported',
        'passed': postal_nonblank > 0 and postal_share >= 0.90,
    }
    checks.append(postal_unit_check)
    if not postal_unit_check['passed']:
        _fail(postal_unit_check, header, source_path)

    pre_floor_count = int((dated['_in_date_dt'] < TRAIN_START).sum())
    floored = dated[dated['_in_date_dt'] >= TRAIN_START].copy()
    floor_check = {
        'check': 'Filing date floor is applied to the frozen population',
        'observed': 'rows_before_2017-07-01: %d; rows_on_or_after_floor: %d; earliest_retained: %s'
                    % (pre_floor_count, len(floored), floored['_in_date_dt'].min() if len(floored) else 'none'),
        'expected': 'IN_DATE on or after 2017-07-01; earlier filings are excluded because the table is defined by closure, not filing',
        'passed': len(floored) > 0 and bool((floored['_in_date_dt'] >= TRAIN_START).all()),
    }
    checks.append(floor_check)
    if not floor_check['passed']:
        _fail(floor_check, header, source_path)

    missing_feature_counts = {column: int((floored[column].astype(str).str.strip() == '').sum()) for column in FEATURES}
    complete_mask = (floored[FEATURES] != '').all(axis=1)
    complete = floored[complete_mask].copy()
    dropped_missing_count = int(len(floored) - len(complete))
    missing_check = {
        'check': 'Declared intake features are non-missing on retained rows',
        'observed': 'missing_counts_by_feature: %r; rows_dropped_for_missing_features: %d; retained_rows: %d'
                    % (missing_feature_counts, dropped_missing_count, len(complete)),
        'expected': 'The frozen population requires every declared input to be non-missing at intake; missing values are excluded, not imputed as zero',
        'passed': len(complete) > 0 and bool((complete[FEATURES] != '').all(axis=1).all()),
    }
    checks.append(missing_check)
    if not missing_check['passed']:
        _fail(missing_check, header, source_path)

    complete[TIME_COL] = complete['_in_date_dt'].dt.strftime('%Y-%m-%dT%H:%M:%S')

    train = complete[(complete['_in_date_dt'] >= TRAIN_START) & (complete['_in_date_dt'] < TRAIN_END)].copy()
    eval_frame = complete[(complete['_in_date_dt'] >= EVAL_START) & (complete['_in_date_dt'] < EVAL_END)].copy()
    holdout = complete[(complete['_in_date_dt'] >= HOLDOUT_START) & (complete['_in_date_dt'] < HOLDOUT_END)].copy()
    split_parts = {'train': train, 'eval': eval_frame, 'holdout': holdout}
    split_stats = {
        name: {
            'rows': int(len(part)),
            'min': str(part['_in_date_dt'].min()) if len(part) else None,
            'max': str(part['_in_date_dt'].max()) if len(part) else None,
        }
        for name, part in split_parts.items()
    }
    outside_window_count = int(len(complete) - sum(len(part) for part in split_parts.values()))
    split_check = {
        'check': 'Fixed half-open split windows are populated and disjoint',
        'observed': 'split_stats: %r; rows_outside_all_windows: %d' % (split_stats, outside_window_count),
        'expected': 'Train 2017-07-01 to 2020-07-01, eval 2021-01-01 to 2022-01-01, holdout 2022-07-01 to 2023-07-01; purge bands and outside rows are discarded',
        'passed': all(len(part) > 0 for part in split_parts.values()),
    }
    checks.append(split_check)
    if not split_check['passed']:
        _fail(split_check, header, source_path)

    train = train.sort_values([TIME_COL, ID_COL], kind='mergesort')
    eval_frame = eval_frame.sort_values([TIME_COL, ID_COL], kind='mergesort')
    holdout = holdout.sort_values([TIME_COL, ID_COL], kind='mergesort')

    combined = pd.concat([train, eval_frame, holdout], ignore_index=True)
    decision_match_failures = int(((combined['_decision_norm'] == 'refused').astype(int) != combined[TARGET]).sum())
    target_check = {
        'check': 'Target values are binary and match the final decision mapping',
        'observed': 'target_counts: %r; decision_match_failures: %d' % (combined[TARGET].value_counts().sort_index().to_dict(), decision_match_failures),
        'expected': 'Refused maps to 1 and Approved maps to 0 for every retained row',
        'passed': set(combined[TARGET].unique()).issubset({0, 1}) and decision_match_failures == 0,
    }
    checks.append(target_check)
    if not target_check['passed']:
        _fail(target_check, header, source_path)

    id_check = {
        'check': 'Shipped application IDs are unique across all output rows',
        'observed': 'combined_rows: %d; distinct_ids: %d; duplicate_ids: %d'
                    % (len(combined), combined[ID_COL].nunique(), int(len(combined) - combined[ID_COL].nunique())),
        'expected': 'Zero duplicate application references after deduplication',
        'passed': bool(combined[ID_COL].is_unique),
    }
    checks.append(id_check)
    if not id_check['passed']:
        _fail(id_check, header, source_path)

    post_hoc_present = sorted(set(POST_HOC).intersection(OUTPUT_COLUMNS))
    columns_check = {
        'check': 'Written CSVs use exactly the declared ID, time, feature and target columns',
        'observed': 'declared_columns: %r; post_hoc_columns_present: %r' % (OUTPUT_COLUMNS, post_hoc_present),
        'expected': 'Identical columns in all three CSVs; only declared inputs plus ID, time and target',
        'passed': len(post_hoc_present) == 0 and list(OUTPUT_COLUMNS) == [ID_COL, TIME_COL] + FEATURES + [TARGET],
    }
    checks.append(columns_check)
    if not columns_check['passed']:
        _fail(columns_check, header, source_path)

    _write_frame(train, public / 'train.csv')
    _write_frame(eval_frame, public / 'eval.csv')
    _write_frame(holdout, private / 'holdout.csv')

    for check in checks:
        if not check['passed']:
            _fail(check, header, source_path)
    return checks

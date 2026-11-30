"""Persistent advisory observation of saved campaign validation metrics."""

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .supervision_trends import analyze, series
from .training_diagnosis import diagnostic_context, screening_issues


RUNTIME = {'source', 'data', 'output', 'resume', 'data_cache', 'gpu', 'threads',
           'max_steps', 'wall_seconds', 'save_predictions'}
AUDIT_KEYS = ('data_hashes', 'source', 'candidate_sources', 'cohort', 'splits', 'plan_provenance')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def inside(root, path):
    resolved = Path(path).resolve()
    if root not in resolved.parents:
        raise ValueError('Input must remain inside the trusted experiment root')
    return resolved


def boundaries(campaign, output, root=None):
    campaign, output = Path(campaign).resolve(), Path(output).resolve()
    root = Path(root).resolve() if root is not None else campaign.parent
    inside(root, campaign)
    if output == root or root in output.parents or output in root.parents:
        raise ValueError('Observer output and experiment root must be disjoint directories')
    return campaign, output, root


def skip_value(text, start):
    stack, quoted, escaped = [], False, False
    for index in range(start, len(text)):
        char = text[index]
        if quoted:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char == '"':
            quoted = True
        elif char in '[{':
            stack.append(char)
        elif char in ']}':
            if not stack:
                return index
            if stack.pop() != ('[' if char == ']' else '{'):
                raise ValueError('Invalid JSON structure')
        elif char == ',' and not stack:
            return index
    raise ValueError('Incomplete report JSON')


def validation_record(path):
    """Skip test and prediction JSON values without decoding their contents."""
    raw = path.read_text(encoding='utf-8-sig')
    decoder, result, seen = json.JSONDecoder(), {}, set()
    position = len(raw) - len(raw.lstrip())
    if raw[position:position + 1] != '{':
        raise ValueError('Expected a report object')
    position += 1
    while True:
        while position < len(raw) and raw[position].isspace():
            position += 1
        if raw[position:position + 1] == '}':
            if raw[position + 1:].strip():
                raise ValueError('Unexpected report content')
            return result
        key, position = decoder.raw_decode(raw, position)
        if not isinstance(key, str) or key in seen:
            raise ValueError('Invalid or duplicate report key')
        seen.add(key)
        while position < len(raw) and raw[position].isspace():
            position += 1
        if raw[position:position + 1] != ':':
            raise ValueError('Expected a report field')
        start = position + 1
        position = skip_value(raw, start)
        if key in ('config', 'audit', 'history', 'architecture', 'reference_semantics'):
            result[key] = json.loads(raw[start:position])
        if raw[position] == ',':
            position += 1


def atomic_json(path, value):
    if path.is_symlink():
        raise ValueError('Observer outputs cannot be symlinks')
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextmanager
def output_lock(output):
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'observer.lock'
    if path.is_symlink():
        raise ValueError('Observer lock cannot be a symlink')
    with path.open('a+b') as stream:
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == 'nt':
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def rules_review(diagnostic):
    issues = screening_issues(diagnostic_context(diagnostic))
    return {'backend': 'rules', 'llm_calls': 0, 'issues': issues,
            'evidence_ids': ['supervision_trends'], 'next_action': 'inspect_supervision' if issues else 'request_measurement',
            'advisory_only': True, 'never_mutates_training': True, 'automatic_changes_applied': False,
            'uncertainty': 'Heuristic screening, not causal attribution, an autonomous repair, or evidence of improved performance.'}


def prefix(record, epoch):
    rows = series(record)
    return {**record, 'history': [{'epoch': row['epoch'], 'validation': row['metrics']}
                                 for row in rows if row['epoch'] <= epoch]}


def campaign_references(spec):
    if 'groups' not in spec:
        pairs = spec['pairs']
        if not isinstance(pairs, list) or not all(isinstance(path, str) for path in pairs):
            raise ValueError('Campaign pairs must be paths')
        return [{'manifest': path} for path in pairs]
    if spec.get('version') != 1 or 'pairs' in spec:
        raise ValueError('Expected one version 1 variant campaign')
    references, names = [], set()
    for group in spec['groups']:
        if group['name'] in names or not isinstance(group['pairs'], list) or not group['pairs']:
            raise ValueError('Invalid campaign group')
        names.add(group['name'])
        references.extend(group['pairs'])
    if not references:
        raise ValueError('Variant campaign has no pairs')
    return references


def release_identities(spec, reference, campaign, root):
    if 'groups' not in spec:
        return {}
    bindings = reference['releases']
    if set(bindings) != {'original', 'agent'}:
        raise ValueError('Each arm needs a release binding')
    result = {}
    for arm, name in bindings.items():
        release = spec['releases'][name]
        path = inside(root, campaign.parent / release['manifest'])
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha != release['sha256']:
            raise ValueError('Release manifest changed')
        result[arm] = {'manifest_sha256': sha, 'commit': release['commit']}
    return result


def observe(campaign, output, root=None, window=5):
    campaign, output, root = boundaries(campaign, output, root)
    if type(window) is not int or window < 2:
        raise ValueError('Window must contain at least two epochs')
    events = output / 'events'
    if events.exists() and (events.is_symlink() or output not in events.resolve().parents):
        raise ValueError('Observer events must remain inside its output directory')
    events.mkdir(parents=True, exist_ok=True)
    state_path = output / 'state.json'
    if state_path.is_symlink():
        raise ValueError('Observer state cannot be a symlink')
    campaign_id = digest(campaign.relative_to(root).as_posix())
    state = json.loads(state_path.read_text()) if state_path.exists() else {'version': 1, 'campaign_id': campaign_id, 'processed': {}}
    if (state.get('version') != 1 or state.get('campaign_id') != campaign_id
            or not isinstance(state.get('processed'), dict)):
        raise ValueError('Observer state belongs to another campaign')
    errors, pairs, created = [], [], []
    implementation = digest({name: hashlib.sha256(Path(__file__).with_name(name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                             for name in ('supervision_monitor.py', 'supervision_trends.py', 'training_diagnosis.py')})

    def emit(pair_id, stream, epoch, records, identities):
        signature = {'pair': pair_id, 'stream': stream, 'epoch': epoch, 'provenance': identities,
                     'window': window, 'observer_implementation_sha256': implementation}
        event_id = digest(signature)
        path = events / (event_id + '.json')
        if event_id in state['processed']:
            if not path.is_file() or path.is_symlink():
                raise ValueError('Previously recorded diagnostic artifact is missing')
            return
        if path.exists():
            if path.is_symlink() or json.loads(path.read_text()).get('event_id') != event_id:
                raise ValueError('Existing diagnostic artifact conflicts with its identity')
        else:
            result = analyze(prefix(records[0], epoch), prefix(records[1], epoch) if len(records) == 2 else None, window)
            artifact = {'event_id': event_id, **signature, 'backend': 'rules', 'advisory_only': True,
                        'never_mutates_training': True, 'diagnostic': result, 'review': rules_review(result)}
            atomic_json(path, artifact)
            created.append(event_id)
        state['processed'][event_id] = path.name
        atomic_json(state_path, state)

    try:
        spec = json.loads(campaign.read_text(encoding='utf-8'))
        references = campaign_references(spec)
    except (OSError, ValueError, KeyError, TypeError):
        errors.append({'source': 'campaign', 'kind': 'unreadable_or_invalid'})
        references = []
    seen = set()
    for reference in references:
        pair_id = digest(str(reference))
        try:
            manifest = inside(root, campaign.parent / reference['manifest'])
            pair_id = digest(manifest.relative_to(root).as_posix())
            if manifest in seen:
                raise ValueError('Duplicate pair manifest')
            seen.add(manifest)
            if 'groups' in spec and hashlib.sha256(manifest.read_bytes()).hexdigest() != reference['sha256']:
                raise ValueError('Pair manifest changed')
            releases = release_identities(spec, reference, campaign, root)
            pair = json.loads(manifest.read_text(encoding='utf-8'))
            jobs = pair['jobs']
            if len(jobs) != 2 or {job['name'] for job in jobs} != {'original', 'agent'}:
                raise ValueError('Observer requires an original and agent pair')
            release = None
            if pair.get('release_manifest'):
                path = inside(root, manifest.parent / pair['release_manifest'])
                release = hashlib.sha256(path.read_bytes()).hexdigest()
            records, identities, epochs = {}, {}, {}
            for job in jobs:
                arm = job['name']
                try:
                    run = inside(root, manifest.parent / job['output'])
                    path = inside(root, run / 'report.json')
                    if not path.exists():
                        epochs[arm] = []
                        continue
                    record = validation_record(path)
                    config, audit = record['config'], record['audit']
                    if not audit.get('data_hashes') or any(config.get(key) != pair.get(key) for key in ('dataset', 'fold')):
                        raise ValueError('Run does not match its pair and data provenance')
                    identity = digest({'config': {key: value for key, value in config.items() if key not in RUNTIME},
                                       'audit': {key: audit.get(key) for key in AUDIT_KEYS},
                                       'release': releases.get(arm, release), 'architecture': record.get('architecture'),
                                       'reference_semantics': record.get('reference_semantics')})
                    epochs[arm] = [row['epoch'] for row in series(record)]
                    records[arm], identities[arm] = record, identity
                    for epoch in epochs[arm]:
                        emit(pair_id, arm, epoch, [record], [identity])
                except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
                    errors.append({'pair_id': pair_id, 'arm': arm, 'kind': 'run_read_or_validation_failed'})
            if len(records) == 2:
                for epoch in sorted(set(epochs['agent']) & set(epochs['original'])):
                    emit(pair_id, 'paired', epoch, [records['agent'], records['original']],
                         [identities['agent'], identities['original']])
            pairs.append({'pair_id': pair_id, 'completed_validation_epochs': epochs})
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
            errors.append({'pair_id': pair_id, 'kind': 'pair_read_or_validation_failed'})
    state.update(checked_at=datetime.now(timezone.utc).isoformat(), backend='rules', advisory_only=True,
                 never_mutates_training=True, llm_calls=0, errors=errors, pairs=pairs, created_events=created,
                 observer_pid=os.getpid(), status='needs_attention' if errors else 'observing')
    atomic_json(state_path, state)
    return {key: value for key, value in state.items() if key != 'processed'} | {'total_events': len(state['processed'])}


def once(campaign, output, root=None, window=5):
    campaign, output, root = boundaries(campaign, output, root)
    with output_lock(output):
        return observe(campaign, output, root, window)

"""Local tamper-evident recordings; no prompts, credentials, or external storage."""
import hashlib
import hmac
import json
import os
from pathlib import Path
from uuid import UUID
from maternal_risk_ai.schemas.demo_recording import DemoRecording

DEFAULT_DIRECTORY = Path(__file__).resolve().parents[3]/'artifacts/demonstrations'


class DemoStore:
    def __init__(self, directory=None):
        self.directory = Path(directory or DEFAULT_DIRECTORY)
        if self.directory.is_symlink():
            raise ValueError('Recording directory cannot be a symbolic link')
        self.directory.mkdir(parents=True,exist_ok=True,mode=0o700)
        self.key_path = self.directory/'.integrity-key'
        if self.key_path.is_symlink():
            raise ValueError('Invalid local recording integrity key')
        if not self.key_path.exists():
            try:
                with os.fdopen(os.open(self.key_path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb') as handle:
                    handle.write(os.urandom(32))
            except FileExistsError:
                pass
        self.key = self.key_path.read_bytes()
        if len(self.key)!=32:
            raise ValueError('Invalid local recording integrity key')

    def path(self, run_id):
        return self.directory/(str(UUID(str(run_id)))+'.json')

    def save(self, recording: DemoRecording):
        recording = DemoRecording.model_validate(recording.model_dump())
        payload = recording.model_dump_json()
        envelope = json.dumps({'payload':payload,'signature':hmac.new(self.key,payload.encode(),hashlib.sha256).hexdigest()})
        with os.fdopen(os.open(self.path(recording.run_id),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'w') as handle:
            handle.write(envelope)

    def get(self, run_id):
        path = self.path(run_id)
        if path.is_symlink() or path.stat().st_size > 5_000_000:
            raise ValueError('Invalid recording file')
        envelope = json.loads(path.read_text())
        payload = envelope['payload']
        expected = hmac.new(self.key,payload.encode(),hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected,envelope['signature']):
            raise ValueError('Recording integrity check failed')
        recording = DemoRecording.model_validate_json(payload)
        if str(recording.run_id)!=str(UUID(str(run_id))):
            raise ValueError('Recording identity mismatch')
        return recording

    def identifiers(self):
        return tuple(sorted(str(UUID(p.stem)) for p in self.directory.glob('*.json') if not p.is_symlink()))

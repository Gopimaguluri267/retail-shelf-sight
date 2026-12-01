"""The app: the pipeline running continuously on live cameras.

live_camera.py       live mode (default): one process per camera tracks the stream and judges each clip as it completes
segment_recorder.py  segments mode (fallback): RTSP -> 5-minute segment files per camera
segment_worker.py    segments mode: segment -> clips -> judge (within budget) -> route -> alerts
db.py                SQLite: segments, clips, answers, alerts, labels, live-camera heartbeats
alerts.py            capped staff alerts ("go offer help")
review/              review app: queue, clip page, verdict buttons, daily summary (templates/, static/)
retention.py         deletes the files of clips nobody needs to look at
config.py            the YAML config, with secrets from environment variables
"""

"""retail-shelf-sight: watch store cameras for moments worth a second look, and put short,
face-blurred clips in front of a person. An alert only ever means "go offer help".

pipeline/  frames -> clips (pose, tracking, triggers, clips, face blur)
judge/     clip -> route (images, prompt, model connection, votes)
service/   the app on live cameras (cameras, review app, alerts, storage)
offline/   run on recordings and images: replay a video through the pipeline; set up shelf zones
cli.py     the `retail-shelf-sight` command
"""

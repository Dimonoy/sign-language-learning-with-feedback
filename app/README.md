# Django ASL prototype (`app/`)

## What this prototype includes
- Django + Channels app for a 5-step ASL learning flow
- Single-page mobile-first UI using Django templates and `django-components`
- White/orange UI theme
- User camera capture and websocket frame streaming to backend
- Mock inference adapter that returns vocabulary probability vectors
- Skip button that turns into Next when predicted label matches the lesson word

## Run locally
1. Install dependencies:
   `python3 -m pip install django channels django-components daphne`
2. Start the app:
   `cd app && python3 manage.py migrate && daphne -b 0.0.0.0 -p 8000 config.asgi:application`
3. Open:
   `http://localhost:8000/`

## Notes
- This is a demo-grade prototype for short-term presentation usage.
- Reference signer videos are placeholders for now.


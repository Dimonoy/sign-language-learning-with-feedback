from django.urls import path

from .consumers import InferenceConsumer

websocket_urlpatterns = [
    path("ws/infer/", InferenceConsumer.as_asgi()),
]

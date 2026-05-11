from django.contrib import admin
from django.urls import path
from learning import views

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", views.lesson_page, name="lesson-page"),
    path("api/lessons/", views.lessons_api, name="lessons-api"),
]

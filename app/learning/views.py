from django.http import JsonResponse
from django.shortcuts import render

from .lessons import LESSONS


def lesson_page(request):
    return render(
        request,
        "learning/lesson.html",
        {
            "lessons": LESSONS,
            "first_lesson": LESSONS[0],
            "match_threshold": 0.8,
        },
    )


def lessons_api(request):
    return JsonResponse({"lessons": LESSONS})

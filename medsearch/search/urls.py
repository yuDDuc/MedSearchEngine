from django.urls import path
from . import views

urlpatterns = [
    path("", views.home, name="home"),
    path("search/", views.search_view, name="search"),
    path("api/search/", views.search_api, name="search_api"),
    path("evaluate-auto/", views.evaluate_auto_view, name="eval_auto"),
]

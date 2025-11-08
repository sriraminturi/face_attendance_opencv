from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('download-csv/', views.download_csv, name='download_csv'),
    path('delete-all/', views.delete_all_students, name='delete_all_students'),
]

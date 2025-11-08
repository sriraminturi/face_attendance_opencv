from django.shortcuts import render, redirect
from django.conf import settings
from .utils import register_face, mark_attendance, train_recognizer
from .models import Student
from django.http import HttpResponse, FileResponse
from django.contrib import messages
import os

def home(request):
    msg = ""
    students = Student.objects.all()

    if request.method == "POST":
        try:
            if "register" in request.POST:
                name = request.POST.get("name", "").strip()
                roll_no = request.POST.get("roll_no", "").strip()
                if not name or not roll_no:
                    msg = "Name and Roll No are required."
                else:
                    success, info = register_face(name, roll_no)
                    msg = info

            elif "attendance" in request.POST:
                ok, info = mark_attendance()
                msg = info

            elif "train" in request.POST:
                ok = train_recognizer()
                msg = "Trained successfully." if ok else "No data to train."

        except Exception as e:
            
            msg = f"Error: {str(e)}"

    return render(request, "home.html", {"msg": msg, "students": students})

def download_csv(request):
    path = os.path.join(settings.MEDIA_ROOT, "attendance.csv")
    if os.path.exists(path):
        return FileResponse(open(path, "rb"), as_attachment=True, filename="attendance.csv")
    return HttpResponse("No attendance recorded yet.")

def delete_all_students(request):
    if request.method == "POST":
        try:
            
            Student.objects.all().delete()
            
            \
            faces_dir = os.path.join(settings.MEDIA_ROOT, "faces")
            if os.path.exists(faces_dir):
                for filename in os.listdir(faces_dir):
                    file_path = os.path.join(faces_dir, filename)
                    if os.path.isfile(file_path):
                        os.remove(file_path)
            
            
            trainer_path = os.path.join(settings.MEDIA_ROOT, "trainer.yml")
            labels_path = os.path.join(settings.MEDIA_ROOT, "labels_map.pkl")
            
            if os.path.exists(trainer_path):
                os.remove(trainer_path)
            if os.path.exists(labels_path):
                os.remove(labels_path)
            
            
            attendance_path = os.path.join(settings.MEDIA_ROOT, "attendance.csv")
            if os.path.exists(attendance_path):
                os.remove(attendance_path)
            
            
            messages.success(request, "All students and related data have been deleted successfully!")
            return redirect('home')
            
        except Exception as e:
            messages.error(request, f"Error deleting students: {str(e)}")
            return redirect('home')
    
    return redirect('home')

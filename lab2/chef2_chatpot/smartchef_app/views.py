from django.shortcuts import render
import os
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile
from .services import analyze_meal

def index(request):
    results = None
    error = None
    description = ""

    if request.method == "POST":
        description = request.POST.get("ingredients", "").strip() 
        image = request.FILES.get("Food_image")

        if not description and not image:
            error = "Please provide a meal description or upload an image."
        else:
            temp_path = None
            try:
                if image:
                    path = default_storage.save(f"temp_{image.name}", ContentFile(image.read()))
                    temp_path = os.path.join(default_storage.location, path)

                response = analyze_meal(description=description, image_path=temp_path)
                
                results = response["messages"][-1].content

            except Exception as e:
                error = f"Something went wrong: {str(e)}"
            
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    return render(request, "chef_app/index.html", {
        "results": results, 
        "error": error, 
        "ingredients": description
    })
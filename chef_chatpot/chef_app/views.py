

from django.shortcuts import render
from .services import chef_response

def index(request):
    results = None
    error = None
    ingredients = ""
    if request.method == "POST":
        ingredients = request.POST.get("ingredients", "")
        image = request.FILES.get("Food_image")
        
        if ingredients or image:
            try:
                results = chef_response(ingredients_text=ingredients, image_file=image)
            except Exception as e:
                error = str(e)
        else:
            error = "Please enter ingredients or upload an image."
                
    return render(request, "chef_app/index.html", {"results": results, "error": error, "ingredients": ingredients})
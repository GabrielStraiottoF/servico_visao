from azure.ai.vision.imageanalysis import ImageAnalysisClient
from azure.ai.vision.imageanalysis.models import VisualFeatures
from azure.core.credentials import AzureKeyCredential

endpoint = "SEU_ENDPOINT"
key = "SUA_CHAVE"

client = ImageAnalysisClient(
    endpoint=endpoint,
    credential=AzureKeyCredential(key)
)

with open("foto.jpg", "rb") as f:
    image_data = f.read()

result = client.analyze(
    image_data=image_data,
    visual_features=[VisualFeatures.CAPTION, VisualFeatures.TAGS, VisualFeatures.OBJECTS]
)

if result.caption is not None:
    print("Legenda:", result.caption.text)

if result.tags is not None:
    print("Tags:")
    for tag in result.tags.list:
        print("-", tag.name)

if result.objects is not None:
    print("Objetos:")
    for obj in result.objects.list:
        print("-", obj.tags[0].name)
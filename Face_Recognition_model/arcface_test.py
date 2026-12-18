from insightface.app import FaceAnalysis

print("loading arcface model.....")

app = FaceAnalysis(
    name = "buffalo_1",
    providers = ["CPUExecutionProvider"]
)

app.prepare(ctx_id=0)


print("Arcface model loaded successfully.....")
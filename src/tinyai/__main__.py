from tinyai import DecisionModel

result = DecisionModel().predict(
    "I need help with billing",
    ["billing", "technical support", "sales"],
)
print(result)

import pkgutil
import langchain
import os

print("LangChain package path:")
print(os.path.dirname(langchain.__file__))

print("\nModules inside langchain:\n")
for module in pkgutil.walk_packages(langchain.__path__, prefix="langchain."):
    print(module.name)

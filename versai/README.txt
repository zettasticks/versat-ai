The project folders are organized in the following manner:

onnx    - transform a onnx model into a cModel
model   - cModel definition, utilities, operator data and utilities used by other packages to create a cModel
codegen - transforms a cModel into the C source/header/binary files

Because of package incompatibility problems and in order to make the project more flexible for future machine learning model formats, we separate the processing of onnx from the versat code generation. The flow right now is:

OnnxModel -> cModel (custom data format) -> CodeGen (C sources/headers and binary files)

Package incompatibilities also make it so that we cannot do these steps directly inside the same script. When needed we 'pickle' the cModel directly and use files operations to transfer data between them.

Because of packages incompatibilities, if/when adding new model formats make sure that the code that loads a model, preprocesses it and generates the cModel does not depend on anything else except the required dependencies for that model. ONNX processing can only depend on ONNX packages and so on. This should also make it easier in the future to handle different versions and whatnot.

The cModel is capable of representing the graphs that OnnxModel can as well as embed testing data which is needed to ensure that versatAI generated code computes the correct values.

The cModel operations are basically ONNX operations with the addition of extra properties in some cases. If adding a new model type later on, then we most likely will make it so that the operations are just the union of all the information needed by all the models that we support and have the code depend on that.



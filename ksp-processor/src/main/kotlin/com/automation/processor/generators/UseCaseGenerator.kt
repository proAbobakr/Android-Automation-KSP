package com.automation.processor.generators

import com.automation.annotations.usecase.*
import com.google.devtools.ksp.processing.CodeGenerator
import com.google.devtools.ksp.processing.Dependencies
import com.google.devtools.ksp.processing.KSPLogger
import com.google.devtools.ksp.processing.Resolver
import com.google.devtools.ksp.symbol.*
import com.squareup.kotlinpoet.*
import com.squareup.kotlinpoet.ParameterizedTypeName.Companion.parameterizedBy
import com.squareup.kotlinpoet.ksp.toClassName
import com.squareup.kotlinpoet.ksp.toTypeName
import com.squareup.kotlinpoet.ksp.writeTo

/**
 * KSP Generator for Use Case classes following Clean Architecture patterns.
 *
 * Processes @GenerateUseCase and @GenerateFlowUseCase annotations and generates:
 * - Use case class with invoke operator
 * - Proper coroutine support
 * - Result wrapper for error handling
 *
 * ## Clean Architecture Use Cases
 *
 * Use Cases (also called Interactors) encapsulate application-specific business rules.
 * They orchestrate the flow of data to and from entities and direct those entities
 * to use their enterprise-wide business rules to achieve the goals of the use case.
 *
 * Key principles:
 * - Single Responsibility: Each use case does one thing
 * - Input/Output: Takes input parameters, returns result
 * - Independence: Doesn't know about UI or database implementation
 */
class UseCaseGenerator(
    codeGenerator: CodeGenerator,
    logger: KSPLogger
) : BaseGenerator(codeGenerator, logger) {

    override fun process(resolver: Resolver): List<KSAnnotated> {
        val deferredSymbols = mutableListOf<KSAnnotated>()

        // Process @GenerateUseCase
        resolver.getSymbolsWithAnnotation(GenerateUseCase::class.qualifiedName!!)
            .filterIsInstance<KSClassDeclaration>()
            .forEach { classDeclaration ->
                if (classDeclaration.containingFile == null) {
                    deferredSymbols.add(classDeclaration)
                    return@forEach
                }
                try {
                    generateUseCase(classDeclaration)
                } catch (e: Exception) {
                    error("Failed to generate UseCase for ${classDeclaration.simpleName.asString()}: ${e.message}")
                }
            }

        // Process @GenerateFlowUseCase
        resolver.getSymbolsWithAnnotation(GenerateFlowUseCase::class.qualifiedName!!)
            .filterIsInstance<KSClassDeclaration>()
            .forEach { classDeclaration ->
                if (classDeclaration.containingFile == null) {
                    deferredSymbols.add(classDeclaration)
                    return@forEach
                }
                try {
                    generateFlowUseCase(classDeclaration)
                } catch (e: Exception) {
                    error("Failed to generate FlowUseCase for ${classDeclaration.simpleName.asString()}: ${e.message}")
                }
            }

        return deferredSymbols
    }

    private fun generateUseCase(classDeclaration: KSClassDeclaration) {
        val packageName = classDeclaration.packageName.asString()
        val specName = classDeclaration.simpleName.asString()

        val annotation = classDeclaration.annotations.find {
            it.shortName.asString() == "GenerateUseCase"
        } ?: return

        val useCaseName = (annotation.arguments.find { it.name?.asString() == "name" }
            ?.value as? String)?.takeIf { it.isNotEmpty() }
            ?: specName.removeSuffix("Spec").removeSuffix("UseCase")

        val repositoryType = annotation.arguments.find { it.name?.asString() == "repositoryClass" }
            ?.value as? KSType

        val dispatcherType = annotation.arguments.find { it.name?.asString() == "dispatcher" }
            ?.value?.toString() ?: "IO"

        // Extract input parameters and output type
        val inputs = mutableListOf<InputParam>()
        var outputType: TypeName = UNIT

        classDeclaration.getAllProperties().forEach { property ->
            when {
                property.annotations.any { it.shortName.asString() == "UseCaseInput" } -> {
                    inputs.add(InputParam(
                        name = property.simpleName.asString(),
                        type = property.type.toTypeName()
                    ))
                }
                property.annotations.any { it.shortName.asString() == "UseCaseOutput" } -> {
                    outputType = property.type.toTypeName()
                }
            }
        }

        val className = "${useCaseName}UseCase"
        val resultType = ClassName("kotlin", "Result").parameterizedBy(outputType)

        val dispatcherClassName = when (dispatcherType) {
            "IO" -> "Dispatchers.IO"
            "DEFAULT" -> "Dispatchers.Default"
            "MAIN" -> "Dispatchers.Main"
            "UNCONFINED" -> "Dispatchers.Unconfined"
            else -> "Dispatchers.IO"
        }

        val classBuilder = TypeSpec.classBuilder(className)
            .addKdoc("""
                Generated Use Case: $className

                Encapsulates the business logic for ${useCaseName.lowercase()}.
                Uses $dispatcherType dispatcher for execution.

                @see $specName
            """.trimIndent())

        // Add repository dependency if specified
        val constructorBuilder = FunSpec.constructorBuilder()

        if (repositoryType != null && repositoryType.declaration.qualifiedName?.asString() != "kotlin.Any") {
            val repoTypeName = repositoryType.toTypeName()
            constructorBuilder.addParameter("repository", repoTypeName)
            classBuilder.addProperty(
                PropertySpec.builder("repository", repoTypeName)
                    .addModifiers(KModifier.PRIVATE)
                    .initializer("repository")
                    .build()
            )
        }

        // Add dispatcher parameter
        val dispatcherTypeName = ClassName("kotlinx.coroutines", "CoroutineDispatcher")
        constructorBuilder.addParameter(
            ParameterSpec.builder("dispatcher", dispatcherTypeName)
                .defaultValue(dispatcherClassName)
                .build()
        )
        classBuilder.addProperty(
            PropertySpec.builder("dispatcher", dispatcherTypeName)
                .addModifiers(KModifier.PRIVATE)
                .initializer("dispatcher")
                .build()
        )

        classBuilder.primaryConstructor(constructorBuilder.build())

        // Generate invoke operator
        val invokeBuilder = FunSpec.builder("invoke")
            .addModifiers(KModifier.SUSPEND, KModifier.OPERATOR)
            .returns(resultType)

        inputs.forEach { input ->
            invokeBuilder.addParameter(input.name, input.type)
        }

        invokeBuilder.addCode(buildCodeBlock {
            addStatement("return withContext(dispatcher) {")
            indent()
            addStatement("runCatching {")
            indent()
            addStatement("// TODO: Implement use case logic")
            addStatement("throw NotImplementedError(%S)", "Implement use case logic")
            unindent()
            addStatement("}")
            unindent()
            addStatement("}")
        })

        classBuilder.addFunction(invokeBuilder.build())

        val fileSpec = FileSpec.builder(packageName, className)
            .addImport("kotlinx.coroutines", "withContext", "Dispatchers")
            .addType(classBuilder.build())
            .build()

        fileSpec.writeTo(codeGenerator, Dependencies(true, classDeclaration.containingFile!!))
        log("Generated UseCase: $className")
    }

    private fun generateFlowUseCase(classDeclaration: KSClassDeclaration) {
        val packageName = classDeclaration.packageName.asString()
        val specName = classDeclaration.simpleName.asString()

        val annotation = classDeclaration.annotations.find {
            it.shortName.asString() == "GenerateFlowUseCase"
        } ?: return

        val useCaseName = (annotation.arguments.find { it.name?.asString() == "name" }
            ?.value as? String)?.takeIf { it.isNotEmpty() }
            ?: specName.removeSuffix("Spec").removeSuffix("UseCase")

        val repositoryType = annotation.arguments.find { it.name?.asString() == "repositoryClass" }
            ?.value as? KSType

        // Extract output type (should be a Flow)
        var outputType: TypeName = ClassName("kotlinx.coroutines.flow", "Flow")
            .parameterizedBy(UNIT)

        classDeclaration.getAllProperties().forEach { property ->
            if (property.annotations.any { it.shortName.asString() == "UseCaseOutput" }) {
                outputType = property.type.toTypeName()
            }
        }

        val className = "${useCaseName}UseCase"

        val classBuilder = TypeSpec.classBuilder(className)
            .addKdoc("""
                Generated Flow Use Case: $className

                Returns a Flow for reactive data observation.

                @see $specName
            """.trimIndent())

        val constructorBuilder = FunSpec.constructorBuilder()

        if (repositoryType != null && repositoryType.declaration.qualifiedName?.asString() != "kotlin.Any") {
            val repoTypeName = repositoryType.toTypeName()
            constructorBuilder.addParameter("repository", repoTypeName)
            classBuilder.addProperty(
                PropertySpec.builder("repository", repoTypeName)
                    .addModifiers(KModifier.PRIVATE)
                    .initializer("repository")
                    .build()
            )
        }

        classBuilder.primaryConstructor(constructorBuilder.build())

        // Generate invoke operator returning Flow
        val invokeBuilder = FunSpec.builder("invoke")
            .addModifiers(KModifier.OPERATOR)
            .returns(outputType)
            .addStatement("return flow {")
            .addStatement("    // TODO: Implement flow emission logic")
            .addStatement("    throw NotImplementedError(%S)", "Implement flow use case logic")
            .addStatement("}")

        classBuilder.addFunction(invokeBuilder.build())

        val fileSpec = FileSpec.builder(packageName, className)
            .addImport("kotlinx.coroutines.flow", "flow")
            .addType(classBuilder.build())
            .build()

        fileSpec.writeTo(codeGenerator, Dependencies(true, classDeclaration.containingFile!!))
        log("Generated FlowUseCase: $className")
    }

    private data class InputParam(
        val name: String,
        val type: TypeName
    )
}

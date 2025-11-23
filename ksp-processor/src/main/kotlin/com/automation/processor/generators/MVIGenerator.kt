package com.automation.processor.generators

import com.automation.annotations.mvi.*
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
 * KSP Generator for MVI (Model-View-Intent) architecture components.
 *
 * Processes @GenerateMVI annotations and generates:
 * - State data class
 * - Intent sealed interface
 * - Effect sealed interface (optional)
 * - ViewModel base implementation
 *
 * ## How KSP Works (Educational)
 *
 * KSP (Kotlin Symbol Processing) is a compiler plugin that allows you to:
 * 1. Inspect Kotlin code at compile time (symbols, annotations, types)
 * 2. Generate new Kotlin source files
 * 3. Validate code and report errors/warnings
 *
 * Key concepts:
 * - Resolver: Provides access to all symbols in the compilation
 * - KSDeclaration: Represents declarations (classes, functions, properties)
 * - KSAnnotation: Represents annotations on declarations
 * - CodeGenerator: Creates output files
 *
 * The process flow:
 * 1. KSP calls process() with a Resolver
 * 2. We query for symbols with our annotations
 * 3. We extract information from those symbols
 * 4. We use KotlinPoet to generate code
 * 5. We write generated code using CodeGenerator
 */
class MVIGenerator(
    codeGenerator: CodeGenerator,
    logger: KSPLogger
) : BaseGenerator(codeGenerator, logger) {

    override fun process(resolver: Resolver): List<KSAnnotated> {
        // Find all symbols annotated with @GenerateMVI
        val symbols = resolver.getSymbolsWithAnnotation(
            GenerateMVI::class.qualifiedName!!
        )

        val deferredSymbols = mutableListOf<KSAnnotated>()

        symbols.filterIsInstance<KSClassDeclaration>().forEach { classDeclaration ->
            if (!classDeclaration.validate()) {
                deferredSymbols.add(classDeclaration)
                return@forEach
            }

            try {
                generateMVIComponents(classDeclaration)
            } catch (e: Exception) {
                error("Failed to generate MVI for ${classDeclaration.simpleName.asString()}: ${e.message}")
            }
        }

        return deferredSymbols
    }

    private fun generateMVIComponents(classDeclaration: KSClassDeclaration) {
        val packageName = classDeclaration.packageName.asString()
        val contractName = classDeclaration.simpleName.asString()

        // Extract annotation parameters
        val annotation = classDeclaration.annotations.find {
            it.shortName.asString() == "GenerateMVI"
        } ?: return

        val stateName = annotation.arguments.find { it.name?.asString() == "stateName" }
            ?.value as? String ?: "${contractName.removeSuffix("Contract")}State"

        val generateEffects = annotation.arguments.find { it.name?.asString() == "generateEffects" }
            ?.value as? Boolean ?: true

        val baseName = contractName.removeSuffix("Contract")

        // Extract state properties, intents, and effects from the interface
        val stateProperties = mutableListOf<StatePropertyInfo>()
        val intents = mutableListOf<IntentInfo>()
        val effects = mutableListOf<EffectInfo>()

        classDeclaration.getAllProperties().forEach { property ->
            if (property.annotations.any { it.shortName.asString() == "StateProperty" }) {
                val defaultValue = property.annotations
                    .find { it.shortName.asString() == "StateProperty" }
                    ?.arguments?.find { it.name?.asString() == "defaultValue" }
                    ?.value as? String ?: ""

                stateProperties.add(StatePropertyInfo(
                    name = property.simpleName.asString(),
                    type = property.type.toTypeName(),
                    defaultValue = defaultValue
                ))
            }
        }

        classDeclaration.getAllFunctions().forEach { function ->
            when {
                function.annotations.any { it.shortName.asString() == "Intent" } -> {
                    intents.add(IntentInfo(
                        name = function.simpleName.asString(),
                        parameters = function.parameters.map { param ->
                            ParameterInfo(
                                name = param.name?.asString() ?: "",
                                type = param.type.toTypeName()
                            )
                        }
                    ))
                }
                function.annotations.any { it.shortName.asString() == "Effect" } -> {
                    effects.add(EffectInfo(
                        name = function.simpleName.asString(),
                        parameters = function.parameters.map { param ->
                            ParameterInfo(
                                name = param.name?.asString() ?: "",
                                type = param.type.toTypeName()
                            )
                        }
                    ))
                }
            }
        }

        // Generate files
        generateStateClass(packageName, stateName, stateProperties, classDeclaration)
        generateIntentSealed(packageName, baseName, intents, classDeclaration)

        if (generateEffects && effects.isNotEmpty()) {
            generateEffectSealed(packageName, baseName, effects, classDeclaration)
        }

        generateViewModel(packageName, baseName, stateName, generateEffects && effects.isNotEmpty(), classDeclaration)

        log("Generated MVI components for $contractName")
    }

    private fun generateStateClass(
        packageName: String,
        stateName: String,
        properties: List<StatePropertyInfo>,
        originatingFile: KSClassDeclaration
    ) {
        val stateClass = TypeSpec.classBuilder(stateName)
            .addModifiers(KModifier.DATA)
            .primaryConstructor(
                FunSpec.constructorBuilder()
                    .apply {
                        properties.forEach { prop ->
                            addParameter(
                                ParameterSpec.builder(prop.name, prop.type)
                                    .apply {
                                        if (prop.defaultValue.isNotEmpty()) {
                                            defaultValue(prop.defaultValue)
                                        }
                                    }
                                    .build()
                            )
                        }
                    }
                    .build()
            )
            .apply {
                properties.forEach { prop ->
                    addProperty(
                        PropertySpec.builder(prop.name, prop.type)
                            .initializer(prop.name)
                            .build()
                    )
                }
            }
            .addKdoc("Generated MVI State class.\n\n@see ${originatingFile.simpleName.asString()}")
            .build()

        val fileSpec = FileSpec.builder(packageName, stateName)
            .addType(stateClass)
            .build()

        fileSpec.writeTo(codeGenerator, Dependencies(true, originatingFile.containingFile!!))
    }

    private fun generateIntentSealed(
        packageName: String,
        baseName: String,
        intents: List<IntentInfo>,
        originatingFile: KSClassDeclaration
    ) {
        val intentName = "${baseName}Intent"

        val intentSealed = TypeSpec.interfaceBuilder(intentName)
            .addModifiers(KModifier.SEALED)
            .addKdoc("Generated MVI Intent sealed interface.\n\n@see ${originatingFile.simpleName.asString()}")
            .apply {
                intents.forEach { intent ->
                    val intentClassName = intent.name.replaceFirstChar { it.uppercaseChar() }

                    if (intent.parameters.isEmpty()) {
                        // Data object for intents without parameters
                        addType(
                            TypeSpec.objectBuilder(intentClassName)
                                .addModifiers(KModifier.DATA)
                                .addSuperinterface(ClassName(packageName, intentName))
                                .build()
                        )
                    } else {
                        // Data class for intents with parameters
                        addType(
                            TypeSpec.classBuilder(intentClassName)
                                .addModifiers(KModifier.DATA)
                                .addSuperinterface(ClassName(packageName, intentName))
                                .primaryConstructor(
                                    FunSpec.constructorBuilder()
                                        .apply {
                                            intent.parameters.forEach { param ->
                                                addParameter(param.name, param.type)
                                            }
                                        }
                                        .build()
                                )
                                .apply {
                                    intent.parameters.forEach { param ->
                                        addProperty(
                                            PropertySpec.builder(param.name, param.type)
                                                .initializer(param.name)
                                                .build()
                                        )
                                    }
                                }
                                .build()
                        )
                    }
                }
            }
            .build()

        val fileSpec = FileSpec.builder(packageName, intentName)
            .addType(intentSealed)
            .build()

        fileSpec.writeTo(codeGenerator, Dependencies(true, originatingFile.containingFile!!))
    }

    private fun generateEffectSealed(
        packageName: String,
        baseName: String,
        effects: List<EffectInfo>,
        originatingFile: KSClassDeclaration
    ) {
        val effectName = "${baseName}Effect"

        val effectSealed = TypeSpec.interfaceBuilder(effectName)
            .addModifiers(KModifier.SEALED)
            .addKdoc("Generated MVI Effect sealed interface for side effects.\n\n@see ${originatingFile.simpleName.asString()}")
            .apply {
                effects.forEach { effect ->
                    val effectClassName = effect.name.replaceFirstChar { it.uppercaseChar() }

                    if (effect.parameters.isEmpty()) {
                        addType(
                            TypeSpec.objectBuilder(effectClassName)
                                .addModifiers(KModifier.DATA)
                                .addSuperinterface(ClassName(packageName, effectName))
                                .build()
                        )
                    } else {
                        addType(
                            TypeSpec.classBuilder(effectClassName)
                                .addModifiers(KModifier.DATA)
                                .addSuperinterface(ClassName(packageName, effectName))
                                .primaryConstructor(
                                    FunSpec.constructorBuilder()
                                        .apply {
                                            effect.parameters.forEach { param ->
                                                addParameter(param.name, param.type)
                                            }
                                        }
                                        .build()
                                )
                                .apply {
                                    effect.parameters.forEach { param ->
                                        addProperty(
                                            PropertySpec.builder(param.name, param.type)
                                                .initializer(param.name)
                                                .build()
                                        )
                                    }
                                }
                                .build()
                        )
                    }
                }
            }
            .build()

        val fileSpec = FileSpec.builder(packageName, effectName)
            .addType(effectSealed)
            .build()

        fileSpec.writeTo(codeGenerator, Dependencies(true, originatingFile.containingFile!!))
    }

    private fun generateViewModel(
        packageName: String,
        baseName: String,
        stateName: String,
        hasEffects: Boolean,
        originatingFile: KSClassDeclaration
    ) {
        val viewModelName = "${baseName}ViewModel"
        val intentName = "${baseName}Intent"
        val effectName = "${baseName}Effect"

        val stateFlowType = ClassName("kotlinx.coroutines.flow", "StateFlow")
            .parameterizedBy(ClassName(packageName, stateName))

        val mutableStateFlowType = ClassName("kotlinx.coroutines.flow", "MutableStateFlow")
            .parameterizedBy(ClassName(packageName, stateName))

        val viewModelBuilder = TypeSpec.classBuilder(viewModelName)
            .addModifiers(KModifier.ABSTRACT)
            .superclass(ClassName("androidx.lifecycle", "ViewModel"))
            .addKdoc("""
                Generated MVI ViewModel base class.

                Extend this class and implement [handleIntent] to process intents.

                @see ${originatingFile.simpleName.asString()}
            """.trimIndent())
            .addProperty(
                PropertySpec.builder("_state", mutableStateFlowType)
                    .addModifiers(KModifier.PRIVATE)
                    .initializer("MutableStateFlow(initialState())")
                    .build()
            )
            .addProperty(
                PropertySpec.builder("state", stateFlowType)
                    .getter(FunSpec.getterBuilder().addStatement("return _state").build())
                    .build()
            )
            .addFunction(
                FunSpec.builder("initialState")
                    .addModifiers(KModifier.ABSTRACT, KModifier.PROTECTED)
                    .returns(ClassName(packageName, stateName))
                    .build()
            )
            .addFunction(
                FunSpec.builder("currentState")
                    .addModifiers(KModifier.PROTECTED)
                    .returns(ClassName(packageName, stateName))
                    .addStatement("return _state.value")
                    .build()
            )
            .addFunction(
                FunSpec.builder("updateState")
                    .addModifiers(KModifier.PROTECTED)
                    .addParameter("reducer", LambdaTypeName.get(
                        receiver = ClassName(packageName, stateName),
                        returnType = ClassName(packageName, stateName)
                    ))
                    .addStatement("_state.value = _state.value.reducer()")
                    .build()
            )
            .addFunction(
                FunSpec.builder("processIntent")
                    .addParameter("intent", ClassName(packageName, intentName))
                    .addStatement("handleIntent(intent)")
                    .build()
            )
            .addFunction(
                FunSpec.builder("handleIntent")
                    .addModifiers(KModifier.ABSTRACT, KModifier.PROTECTED)
                    .addParameter("intent", ClassName(packageName, intentName))
                    .build()
            )

        if (hasEffects) {
            val sharedFlowType = ClassName("kotlinx.coroutines.flow", "SharedFlow")
                .parameterizedBy(ClassName(packageName, effectName))

            val mutableSharedFlowType = ClassName("kotlinx.coroutines.flow", "MutableSharedFlow")
                .parameterizedBy(ClassName(packageName, effectName))

            viewModelBuilder.addProperty(
                PropertySpec.builder("_effects", mutableSharedFlowType)
                    .addModifiers(KModifier.PRIVATE)
                    .initializer("MutableSharedFlow()")
                    .build()
            )
            .addProperty(
                PropertySpec.builder("effects", sharedFlowType)
                    .getter(FunSpec.getterBuilder().addStatement("return _effects").build())
                    .build()
            )
            .addFunction(
                FunSpec.builder("emitEffect")
                    .addModifiers(KModifier.PROTECTED, KModifier.SUSPEND)
                    .addParameter("effect", ClassName(packageName, effectName))
                    .addStatement("_effects.emit(effect)")
                    .build()
            )
        }

        val fileSpec = FileSpec.builder(packageName, viewModelName)
            .addImport("kotlinx.coroutines.flow", "MutableStateFlow", "MutableSharedFlow")
            .addType(viewModelBuilder.build())
            .build()

        fileSpec.writeTo(codeGenerator, Dependencies(true, originatingFile.containingFile!!))
    }

    // Helper data classes
    private data class StatePropertyInfo(
        val name: String,
        val type: TypeName,
        val defaultValue: String
    )

    private data class IntentInfo(
        val name: String,
        val parameters: List<ParameterInfo>
    )

    private data class EffectInfo(
        val name: String,
        val parameters: List<ParameterInfo>
    )

    private data class ParameterInfo(
        val name: String,
        val type: TypeName
    )

    private fun KSClassDeclaration.validate(): Boolean {
        return this.containingFile != null
    }
}

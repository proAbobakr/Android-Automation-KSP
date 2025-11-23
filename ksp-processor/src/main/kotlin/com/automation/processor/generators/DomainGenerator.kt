package com.automation.processor.generators

import com.automation.annotations.domain.*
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
 * KSP Generator for Domain Layer components.
 *
 * Processes annotations:
 * - @GenerateEntity: Generates domain entities
 * - @GenerateMapper: Generates mappers between types
 * - @GenerateResult: Generates sealed Result wrappers
 * - @GenerateValueObject: Generates value objects with validation
 *
 * ## Domain Layer in Clean Architecture
 *
 * The domain layer contains:
 * - Entities: Pure business objects
 * - Value Objects: Immutable objects defined by their attributes
 * - Mappers: Transform between layers
 * - Result types: Standardized error handling
 */
class DomainGenerator(
    codeGenerator: CodeGenerator,
    logger: KSPLogger
) : BaseGenerator(codeGenerator, logger) {

    override fun process(resolver: Resolver): List<KSAnnotated> {
        val deferredSymbols = mutableListOf<KSAnnotated>()

        // Process @GenerateEntity
        resolver.getSymbolsWithAnnotation(GenerateEntity::class.qualifiedName!!)
            .filterIsInstance<KSClassDeclaration>()
            .forEach { classDeclaration ->
                if (classDeclaration.containingFile == null) {
                    deferredSymbols.add(classDeclaration)
                    return@forEach
                }
                try {
                    generateEntity(classDeclaration)
                } catch (e: Exception) {
                    error("Failed to generate Entity for ${classDeclaration.simpleName.asString()}: ${e.message}")
                }
            }

        // Process @GenerateMapper
        resolver.getSymbolsWithAnnotation(GenerateMapper::class.qualifiedName!!)
            .filterIsInstance<KSClassDeclaration>()
            .forEach { classDeclaration ->
                if (classDeclaration.containingFile == null) {
                    deferredSymbols.add(classDeclaration)
                    return@forEach
                }
                try {
                    generateMapper(classDeclaration)
                } catch (e: Exception) {
                    error("Failed to generate Mapper for ${classDeclaration.simpleName.asString()}: ${e.message}")
                }
            }

        // Process @GenerateResult
        resolver.getSymbolsWithAnnotation(GenerateResult::class.qualifiedName!!)
            .filterIsInstance<KSClassDeclaration>()
            .forEach { classDeclaration ->
                if (classDeclaration.containingFile == null) {
                    deferredSymbols.add(classDeclaration)
                    return@forEach
                }
                try {
                    generateResult(classDeclaration)
                } catch (e: Exception) {
                    error("Failed to generate Result for ${classDeclaration.simpleName.asString()}: ${e.message}")
                }
            }

        // Process @GenerateValueObject
        resolver.getSymbolsWithAnnotation(GenerateValueObject::class.qualifiedName!!)
            .filterIsInstance<KSClassDeclaration>()
            .forEach { classDeclaration ->
                if (classDeclaration.containingFile == null) {
                    deferredSymbols.add(classDeclaration)
                    return@forEach
                }
                try {
                    generateValueObject(classDeclaration)
                } catch (e: Exception) {
                    error("Failed to generate ValueObject for ${classDeclaration.simpleName.asString()}: ${e.message}")
                }
            }

        return deferredSymbols
    }

    private fun generateEntity(classDeclaration: KSClassDeclaration) {
        val packageName = classDeclaration.packageName.asString()
        val specName = classDeclaration.simpleName.asString()

        val annotation = classDeclaration.annotations.find {
            it.shortName.asString() == "GenerateEntity"
        } ?: return

        val entityName = (annotation.arguments.find { it.name?.asString() == "name" }
            ?.value as? String)?.takeIf { it.isNotEmpty() }
            ?: specName.removeSuffix("Spec")

        // Extract properties
        val properties = mutableListOf<EntityPropertyInfo>()

        classDeclaration.getAllProperties().forEach { property ->
            val propAnnotation = property.annotations.find { it.shortName.asString() == "EntityProperty" }

            val nullable = propAnnotation?.arguments
                ?.find { it.name?.asString() == "nullable" }
                ?.value as? Boolean ?: false

            val defaultValue = propAnnotation?.arguments
                ?.find { it.name?.asString() == "defaultValue" }
                ?.value as? String ?: ""

            properties.add(EntityPropertyInfo(
                name = property.simpleName.asString(),
                type = property.type.toTypeName(),
                nullable = nullable,
                defaultValue = defaultValue
            ))
        }

        // Generate data class
        val classBuilder = TypeSpec.classBuilder(entityName)
            .addModifiers(KModifier.DATA)
            .addKdoc("""
                Generated Domain Entity: $entityName

                Pure business object representing domain data.

                @see $specName
            """.trimIndent())

        val constructorBuilder = FunSpec.constructorBuilder()

        properties.forEach { prop ->
            val paramBuilder = ParameterSpec.builder(prop.name, prop.type)

            if (prop.defaultValue.isNotEmpty()) {
                paramBuilder.defaultValue(prop.defaultValue)
            } else if (prop.nullable) {
                paramBuilder.defaultValue("null")
            }

            constructorBuilder.addParameter(paramBuilder.build())

            classBuilder.addProperty(
                PropertySpec.builder(prop.name, prop.type)
                    .initializer(prop.name)
                    .build()
            )
        }

        classBuilder.primaryConstructor(constructorBuilder.build())

        val fileSpec = FileSpec.builder(packageName, entityName)
            .addType(classBuilder.build())
            .build()

        fileSpec.writeTo(codeGenerator, Dependencies(true, classDeclaration.containingFile!!))
        log("Generated Entity: $entityName")
    }

    private fun generateMapper(classDeclaration: KSClassDeclaration) {
        val packageName = classDeclaration.packageName.asString()
        val specName = classDeclaration.simpleName.asString()

        val annotation = classDeclaration.annotations.find {
            it.shortName.asString() == "GenerateMapper"
        } ?: return

        val fromType = annotation.arguments.find { it.name?.asString() == "fromClass" }
            ?.value as? KSType

        val toType = annotation.arguments.find { it.name?.asString() == "toClass" }
            ?.value as? KSType

        val mapperName = (annotation.arguments.find { it.name?.asString() == "name" }
            ?.value as? String)?.takeIf { it.isNotEmpty() }
            ?: specName.removeSuffix("Spec").removeSuffix("Mapper")

        val className = "${mapperName}Mapper"

        if (fromType == null || toType == null) {
            error("Mapper requires fromClass and toClass to be specified")
            return
        }

        val fromTypeName = fromType.toTypeName()
        val toTypeName = toType.toTypeName()

        // Extract @MapField annotations from the interface methods
        val fieldMappings = mutableListOf<FieldMapping>()

        classDeclaration.annotations
            .filter { it.shortName.asString() == "MapField" }
            .forEach { mapFieldAnnotation ->
                val from = mapFieldAnnotation.arguments.find { it.name?.asString() == "from" }
                    ?.value as? String ?: ""
                val to = mapFieldAnnotation.arguments.find { it.name?.asString() == "to" }
                    ?.value as? String ?: ""
                val transformer = mapFieldAnnotation.arguments.find { it.name?.asString() == "transformer" }
                    ?.value as? String ?: ""

                if (from.isNotEmpty() && to.isNotEmpty()) {
                    fieldMappings.add(FieldMapping(from, to, transformer))
                }
            }

        // Also check methods for @MapField
        classDeclaration.getAllFunctions().forEach { function ->
            function.annotations
                .filter { it.shortName.asString() == "MapField" }
                .forEach { mapFieldAnnotation ->
                    val from = mapFieldAnnotation.arguments.find { it.name?.asString() == "from" }
                        ?.value as? String ?: ""
                    val to = mapFieldAnnotation.arguments.find { it.name?.asString() == "to" }
                        ?.value as? String ?: ""
                    val transformer = mapFieldAnnotation.arguments.find { it.name?.asString() == "transformer" }
                        ?.value as? String ?: ""

                    if (from.isNotEmpty() && to.isNotEmpty()) {
                        fieldMappings.add(FieldMapping(from, to, transformer))
                    }
                }
        }

        // Generate object mapper
        val objectBuilder = TypeSpec.objectBuilder(className)
            .addKdoc("""
                Generated Mapper: $className

                Maps from: $fromTypeName
                Maps to: $toTypeName

                @see $specName
            """.trimIndent())

        // Generate map function
        val mapFunBuilder = FunSpec.builder("map")
            .addParameter("from", fromTypeName)
            .returns(toTypeName)
            .addCode(buildCodeBlock {
                addStatement("return %T(", toTypeName)
                indent()
                if (fieldMappings.isNotEmpty()) {
                    fieldMappings.forEachIndexed { index, mapping ->
                        val suffix = if (index < fieldMappings.size - 1) "," else ""
                        if (mapping.transformer.isNotEmpty()) {
                            addStatement("${mapping.to} = ${mapping.transformer}.transform(from.${mapping.from})$suffix")
                        } else {
                            addStatement("${mapping.to} = from.${mapping.from}$suffix")
                        }
                    }
                } else {
                    addStatement("// TODO: Add field mappings using @MapField annotation")
                }
                unindent()
                addStatement(")")
            })

        objectBuilder.addFunction(mapFunBuilder.build())

        // Generate mapList extension function
        val listFromType = ClassName("kotlin.collections", "List").parameterizedBy(fromTypeName)
        val listToType = ClassName("kotlin.collections", "List").parameterizedBy(toTypeName)

        objectBuilder.addFunction(
            FunSpec.builder("mapList")
                .addParameter("list", listFromType)
                .returns(listToType)
                .addStatement("return list.map { map(it) }")
                .build()
        )

        val fileSpec = FileSpec.builder(packageName, className)
            .addType(objectBuilder.build())
            .build()

        fileSpec.writeTo(codeGenerator, Dependencies(true, classDeclaration.containingFile!!))
        log("Generated Mapper: $className")
    }

    private fun generateResult(classDeclaration: KSClassDeclaration) {
        val packageName = classDeclaration.packageName.asString()
        val specName = classDeclaration.simpleName.asString()

        val annotation = classDeclaration.annotations.find {
            it.shortName.asString() == "GenerateResult"
        } ?: return

        val resultName = (annotation.arguments.find { it.name?.asString() == "name" }
            ?.value as? String)?.takeIf { it.isNotEmpty() }
            ?: specName.removeSuffix("Spec").removeSuffix("Result") + "Result"

        val successType = annotation.arguments.find { it.name?.asString() == "successType" }
            ?.value as? KSType

        val errorTypes = annotation.arguments.find { it.name?.asString() == "errorTypes" }
            ?.value as? List<*> ?: emptyList<String>()

        val successTypeName = successType?.toTypeName() ?: ANY

        // Generate sealed class
        val sealedClassBuilder = TypeSpec.classBuilder(resultName)
            .addModifiers(KModifier.SEALED)
            .addKdoc("""
                Generated Result wrapper: $resultName

                Provides type-safe error handling for domain operations.

                @see $specName
            """.trimIndent())

        // Success class
        sealedClassBuilder.addType(
            TypeSpec.classBuilder("Success")
                .addModifiers(KModifier.DATA)
                .superclass(ClassName(packageName, resultName))
                .primaryConstructor(
                    FunSpec.constructorBuilder()
                        .addParameter("data", successTypeName)
                        .build()
                )
                .addProperty(
                    PropertySpec.builder("data", successTypeName)
                        .initializer("data")
                        .build()
                )
                .build()
        )

        // Error sealed class
        val errorSealedBuilder = TypeSpec.classBuilder("Error")
            .addModifiers(KModifier.SEALED)
            .superclass(ClassName(packageName, resultName))

        // Add custom error types
        errorTypes.filterIsInstance<String>().forEach { errorType ->
            errorSealedBuilder.addType(
                TypeSpec.classBuilder(errorType)
                    .addModifiers(KModifier.DATA)
                    .superclass(ClassName(packageName, resultName, "Error"))
                    .primaryConstructor(
                        FunSpec.constructorBuilder()
                            .addParameter("message", STRING)
                            .addParameter(
                                ParameterSpec.builder("cause", THROWABLE.copy(nullable = true))
                                    .defaultValue("null")
                                    .build()
                            )
                            .build()
                    )
                    .addProperty(
                        PropertySpec.builder("message", STRING)
                            .initializer("message")
                            .build()
                    )
                    .addProperty(
                        PropertySpec.builder("cause", THROWABLE.copy(nullable = true))
                            .initializer("cause")
                            .build()
                    )
                    .build()
            )
        }

        // Add generic Unknown error
        errorSealedBuilder.addType(
            TypeSpec.classBuilder("Unknown")
                .addModifiers(KModifier.DATA)
                .superclass(ClassName(packageName, resultName, "Error"))
                .primaryConstructor(
                    FunSpec.constructorBuilder()
                        .addParameter("throwable", THROWABLE)
                        .build()
                )
                .addProperty(
                    PropertySpec.builder("throwable", THROWABLE)
                        .initializer("throwable")
                        .build()
                )
                .build()
        )

        sealedClassBuilder.addType(errorSealedBuilder.build())

        // Loading object
        sealedClassBuilder.addType(
            TypeSpec.objectBuilder("Loading")
                .addModifiers(KModifier.DATA)
                .superclass(ClassName(packageName, resultName))
                .build()
        )

        // Add helper extension functions
        val fileBuilder = FileSpec.builder(packageName, resultName)
            .addType(sealedClassBuilder.build())

        // isSuccess extension
        fileBuilder.addProperty(
            PropertySpec.builder("isSuccess", BOOLEAN)
                .receiver(ClassName(packageName, resultName))
                .getter(FunSpec.getterBuilder()
                    .addStatement("return this is %T.Success", ClassName(packageName, resultName))
                    .build())
                .build()
        )

        // isError extension
        fileBuilder.addProperty(
            PropertySpec.builder("isError", BOOLEAN)
                .receiver(ClassName(packageName, resultName))
                .getter(FunSpec.getterBuilder()
                    .addStatement("return this is %T.Error", ClassName(packageName, resultName))
                    .build())
                .build()
        )

        // isLoading extension
        fileBuilder.addProperty(
            PropertySpec.builder("isLoading", BOOLEAN)
                .receiver(ClassName(packageName, resultName))
                .getter(FunSpec.getterBuilder()
                    .addStatement("return this is %T.Loading", ClassName(packageName, resultName))
                    .build())
                .build()
        )

        // getOrNull extension
        fileBuilder.addFunction(
            FunSpec.builder("getOrNull")
                .receiver(ClassName(packageName, resultName))
                .returns(successTypeName.copy(nullable = true))
                .addStatement("return (this as? %T.Success)?.data", ClassName(packageName, resultName))
                .build()
        )

        fileBuilder.build().writeTo(codeGenerator, Dependencies(true, classDeclaration.containingFile!!))
        log("Generated Result: $resultName")
    }

    private fun generateValueObject(classDeclaration: KSClassDeclaration) {
        val packageName = classDeclaration.packageName.asString()
        val specName = classDeclaration.simpleName.asString()

        val annotation = classDeclaration.annotations.find {
            it.shortName.asString() == "GenerateValueObject"
        } ?: return

        val voName = (annotation.arguments.find { it.name?.asString() == "name" }
            ?.value as? String)?.takeIf { it.isNotEmpty() }
            ?: specName.removeSuffix("Spec")

        // Find the value property with validation
        var valueProperty: ValuePropertyInfo? = null

        classDeclaration.getAllProperties().forEach { property ->
            if (property.annotations.any { it.shortName.asString() == "ValueProperty" }) {
                val validation = property.annotations.find { it.shortName.asString() == "Validation" }

                val pattern = validation?.arguments
                    ?.find { it.name?.asString() == "pattern" }
                    ?.value as? String ?: ""

                val message = validation?.arguments
                    ?.find { it.name?.asString() == "message" }
                    ?.value as? String ?: "Validation failed"

                val minLength = validation?.arguments
                    ?.find { it.name?.asString() == "minLength" }
                    ?.value as? Int ?: -1

                val maxLength = validation?.arguments
                    ?.find { it.name?.asString() == "maxLength" }
                    ?.value as? Int ?: -1

                valueProperty = ValuePropertyInfo(
                    name = property.simpleName.asString(),
                    type = property.type.toTypeName(),
                    pattern = pattern,
                    message = message,
                    minLength = minLength,
                    maxLength = maxLength
                )
            }
        }

        if (valueProperty == null) {
            error("ValueObject requires at least one @ValueProperty")
            return
        }

        val prop = valueProperty!!

        // Generate inline value class
        val classBuilder = TypeSpec.classBuilder(voName)
            .addAnnotation(ClassName("kotlin.jvm", "JvmInline"))
            .addModifiers(KModifier.VALUE)
            .addKdoc("""
                Generated Value Object: $voName

                Immutable value type with built-in validation.

                @see $specName
            """.trimIndent())
            .primaryConstructor(
                FunSpec.constructorBuilder()
                    .addModifiers(KModifier.PRIVATE)
                    .addParameter(prop.name, prop.type)
                    .build()
            )
            .addProperty(
                PropertySpec.builder(prop.name, prop.type)
                    .initializer(prop.name)
                    .build()
            )

        // Generate companion object with factory methods
        val companionBuilder = TypeSpec.companionObjectBuilder()

        // Add pattern regex if specified
        if (prop.pattern.isNotEmpty()) {
            companionBuilder.addProperty(
                PropertySpec.builder("pattern", ClassName("kotlin.text", "Regex"))
                    .addModifiers(KModifier.PRIVATE)
                    .initializer("%S.toRegex()", prop.pattern)
                    .build()
            )
        }

        // Validation function
        val validateBuilder = FunSpec.builder("validate")
            .addModifiers(KModifier.PRIVATE)
            .addParameter(prop.name, prop.type)
            .returns(BOOLEAN)
            .addCode(buildCodeBlock {
                val conditions = mutableListOf<String>()

                if (prop.pattern.isNotEmpty()) {
                    conditions.add("pattern.matches(${prop.name})")
                }
                if (prop.minLength >= 0) {
                    conditions.add("${prop.name}.length >= ${prop.minLength}")
                }
                if (prop.maxLength >= 0) {
                    conditions.add("${prop.name}.length <= ${prop.maxLength}")
                }

                if (conditions.isNotEmpty()) {
                    addStatement("return ${conditions.joinToString(" && ")}")
                } else {
                    addStatement("return true")
                }
            })

        companionBuilder.addFunction(validateBuilder.build())

        // Safe factory (returns Result)
        val resultType = ClassName("kotlin", "Result").parameterizedBy(ClassName(packageName, voName))

        companionBuilder.addFunction(
            FunSpec.builder("create")
                .addParameter(prop.name, prop.type)
                .returns(resultType)
                .addCode(buildCodeBlock {
                    addStatement("return if (validate(${prop.name})) {")
                    indent()
                    addStatement("Result.success(%T(${prop.name}))", ClassName(packageName, voName))
                    unindent()
                    addStatement("} else {")
                    indent()
                    addStatement("Result.failure(IllegalArgumentException(%S))", prop.message)
                    unindent()
                    addStatement("}")
                })
                .build()
        )

        // Unsafe factory (throws exception)
        companionBuilder.addFunction(
            FunSpec.builder("createUnsafe")
                .addParameter(prop.name, prop.type)
                .returns(ClassName(packageName, voName))
                .addCode(buildCodeBlock {
                    addStatement("require(validate(${prop.name})) { %S }", prop.message)
                    addStatement("return %T(${prop.name})", ClassName(packageName, voName))
                })
                .build()
        )

        classBuilder.addType(companionBuilder.build())

        val fileSpec = FileSpec.builder(packageName, voName)
            .addType(classBuilder.build())
            .build()

        fileSpec.writeTo(codeGenerator, Dependencies(true, classDeclaration.containingFile!!))
        log("Generated ValueObject: $voName")
    }

    private data class EntityPropertyInfo(
        val name: String,
        val type: TypeName,
        val nullable: Boolean,
        val defaultValue: String
    )

    private data class FieldMapping(
        val from: String,
        val to: String,
        val transformer: String
    )

    private data class ValuePropertyInfo(
        val name: String,
        val type: TypeName,
        val pattern: String,
        val message: String,
        val minLength: Int,
        val maxLength: Int
    )
}

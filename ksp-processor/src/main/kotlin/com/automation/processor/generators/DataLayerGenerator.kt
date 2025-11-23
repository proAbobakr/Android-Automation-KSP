package com.automation.processor.generators

import com.automation.annotations.data.*
import com.google.devtools.ksp.processing.CodeGenerator
import com.google.devtools.ksp.processing.Dependencies
import com.google.devtools.ksp.processing.KSPLogger
import com.google.devtools.ksp.processing.Resolver
import com.google.devtools.ksp.symbol.*
import com.squareup.kotlinpoet.*
import com.squareup.kotlinpoet.ksp.toClassName
import com.squareup.kotlinpoet.ksp.toTypeName
import com.squareup.kotlinpoet.ksp.writeTo

/**
 * KSP Generator for Data Layer components.
 *
 * Processes annotations:
 * - @GenerateApi: Generates Retrofit API interfaces
 * - @GenerateDto: Generates DTOs with Moshi annotations and mappers
 * - @GenerateRoomEntity: Generates Room entities
 * - @GenerateDao: Generates Room DAOs
 *
 * ## Data Layer in Clean Architecture
 *
 * The data layer is responsible for:
 * - Network operations (APIs, DTOs)
 * - Local persistence (Room entities, DAOs)
 * - Data mapping between layers
 * - Caching strategies
 */
class DataLayerGenerator(
    codeGenerator: CodeGenerator,
    logger: KSPLogger
) : BaseGenerator(codeGenerator, logger) {

    override fun process(resolver: Resolver): List<KSAnnotated> {
        val deferredSymbols = mutableListOf<KSAnnotated>()

        // Process @GenerateDto
        resolver.getSymbolsWithAnnotation(GenerateDto::class.qualifiedName!!)
            .filterIsInstance<KSClassDeclaration>()
            .forEach { classDeclaration ->
                if (classDeclaration.containingFile == null) {
                    deferredSymbols.add(classDeclaration)
                    return@forEach
                }
                try {
                    generateDto(classDeclaration)
                } catch (e: Exception) {
                    error("Failed to generate DTO for ${classDeclaration.simpleName.asString()}: ${e.message}")
                }
            }

        // Process @GenerateRoomEntity
        resolver.getSymbolsWithAnnotation(GenerateRoomEntity::class.qualifiedName!!)
            .filterIsInstance<KSClassDeclaration>()
            .forEach { classDeclaration ->
                if (classDeclaration.containingFile == null) {
                    deferredSymbols.add(classDeclaration)
                    return@forEach
                }
                try {
                    generateRoomEntity(classDeclaration)
                } catch (e: Exception) {
                    error("Failed to generate RoomEntity for ${classDeclaration.simpleName.asString()}: ${e.message}")
                }
            }

        // Process @GenerateDao
        resolver.getSymbolsWithAnnotation(GenerateDao::class.qualifiedName!!)
            .filterIsInstance<KSClassDeclaration>()
            .forEach { classDeclaration ->
                if (classDeclaration.containingFile == null) {
                    deferredSymbols.add(classDeclaration)
                    return@forEach
                }
                try {
                    generateDao(classDeclaration)
                } catch (e: Exception) {
                    error("Failed to generate DAO for ${classDeclaration.simpleName.asString()}: ${e.message}")
                }
            }

        return deferredSymbols
    }

    private fun generateDto(classDeclaration: KSClassDeclaration) {
        val packageName = classDeclaration.packageName.asString()
        val specName = classDeclaration.simpleName.asString()

        val annotation = classDeclaration.annotations.find {
            it.shortName.asString() == "GenerateDto"
        } ?: return

        val entityType = annotation.arguments.find { it.name?.asString() == "entityClass" }
            ?.value as? KSType

        val dtoName = (annotation.arguments.find { it.name?.asString() == "name" }
            ?.value as? String)?.takeIf { it.isNotEmpty() }
            ?: specName.removeSuffix("Spec").removeSuffix("Dto")

        val className = "${dtoName}Dto"

        // Extract fields
        val fields = mutableListOf<DtoFieldInfo>()

        classDeclaration.getAllProperties().forEach { property ->
            val fieldAnnotation = property.annotations.find { it.shortName.asString() == "DtoField" }

            val mappedTo = fieldAnnotation?.arguments
                ?.find { it.name?.asString() == "mappedTo" }
                ?.value as? String ?: property.simpleName.asString()

            val transformer = fieldAnnotation?.arguments
                ?.find { it.name?.asString() == "transformer" }
                ?.value as? String ?: ""

            val jsonName = fieldAnnotation?.arguments
                ?.find { it.name?.asString() == "jsonName" }
                ?.value as? String ?: ""

            fields.add(DtoFieldInfo(
                name = property.simpleName.asString(),
                type = property.type.toTypeName(),
                mappedTo = mappedTo,
                transformer = transformer,
                jsonName = jsonName.takeIf { it.isNotEmpty() } ?: property.simpleName.asString()
            ))
        }

        // Generate DTO class
        val classBuilder = TypeSpec.classBuilder(className)
            .addModifiers(KModifier.DATA)
            .addAnnotation(
                AnnotationSpec.builder(ClassName("com.squareup.moshi", "JsonClass"))
                    .addMember("generateAdapter = true")
                    .build()
            )
            .addKdoc("""
                Generated DTO class with Moshi serialization.

                Maps to/from domain entity: ${entityType?.declaration?.simpleName?.asString() ?: "Unknown"}

                @see $specName
            """.trimIndent())

        val constructorBuilder = FunSpec.constructorBuilder()

        fields.forEach { field ->
            val paramBuilder = ParameterSpec.builder(field.name, field.type)

            constructorBuilder.addParameter(paramBuilder.build())

            classBuilder.addProperty(
                PropertySpec.builder(field.name, field.type)
                    .initializer(field.name)
                    .addAnnotation(
                        AnnotationSpec.builder(ClassName("com.squareup.moshi", "Json"))
                            .addMember("name = %S", field.jsonName)
                            .build()
                    )
                    .build()
            )
        }

        classBuilder.primaryConstructor(constructorBuilder.build())

        // Add toDomain() function
        if (entityType != null && entityType.declaration.qualifiedName?.asString() != "kotlin.Any") {
            val entityTypeName = entityType.toTypeName()

            val toDomainBuilder = FunSpec.builder("toDomain")
                .returns(entityTypeName)
                .addCode(buildCodeBlock {
                    addStatement("return %T(", entityTypeName)
                    indent()
                    fields.forEachIndexed { index, field ->
                        val suffix = if (index < fields.size - 1) "," else ""
                        if (field.transformer.isNotEmpty()) {
                            addStatement("${field.mappedTo} = ${field.transformer}.transform(${field.name})$suffix")
                        } else {
                            addStatement("${field.mappedTo} = ${field.name}$suffix")
                        }
                    }
                    unindent()
                    addStatement(")")
                })

            classBuilder.addFunction(toDomainBuilder.build())

            // Add companion object with fromDomain()
            val companionBuilder = TypeSpec.companionObjectBuilder()
                .addFunction(
                    FunSpec.builder("fromDomain")
                        .addParameter("entity", entityTypeName)
                        .returns(ClassName(packageName, className))
                        .addCode(buildCodeBlock {
                            addStatement("return %T(", ClassName(packageName, className))
                            indent()
                            fields.forEachIndexed { index, field ->
                                val suffix = if (index < fields.size - 1) "," else ""
                                if (field.transformer.isNotEmpty()) {
                                    addStatement("${field.name} = ${field.transformer}.reverseTransform(entity.${field.mappedTo})$suffix")
                                } else {
                                    addStatement("${field.name} = entity.${field.mappedTo}$suffix")
                                }
                            }
                            unindent()
                            addStatement(")")
                        })
                        .build()
                )
                .build()

            classBuilder.addType(companionBuilder)
        }

        val fileSpec = FileSpec.builder(packageName, className)
            .addType(classBuilder.build())
            .build()

        fileSpec.writeTo(codeGenerator, Dependencies(true, classDeclaration.containingFile!!))
        log("Generated DTO: $className")
    }

    private fun generateRoomEntity(classDeclaration: KSClassDeclaration) {
        val packageName = classDeclaration.packageName.asString()
        val specName = classDeclaration.simpleName.asString()

        val annotation = classDeclaration.annotations.find {
            it.shortName.asString() == "GenerateRoomEntity"
        } ?: return

        val tableName = annotation.arguments.find { it.name?.asString() == "tableName" }
            ?.value as? String ?: specName.lowercase()

        val entityType = annotation.arguments.find { it.name?.asString() == "entityClass" }
            ?.value as? KSType

        val entityName = specName.removeSuffix("Spec").removeSuffix("Entity") + "Entity"

        // Extract fields
        val fields = mutableListOf<EntityFieldInfo>()

        classDeclaration.getAllProperties().forEach { property ->
            val fieldAnnotation = property.annotations.find { it.shortName.asString() == "EntityField" }

            val columnName = fieldAnnotation?.arguments
                ?.find { it.name?.asString() == "columnName" }
                ?.value as? String ?: ""

            val isPrimaryKey = fieldAnnotation?.arguments
                ?.find { it.name?.asString() == "isPrimaryKey" }
                ?.value as? Boolean ?: false

            val autoGenerate = fieldAnnotation?.arguments
                ?.find { it.name?.asString() == "autoGenerate" }
                ?.value as? Boolean ?: false

            val indexed = fieldAnnotation?.arguments
                ?.find { it.name?.asString() == "indexed" }
                ?.value as? Boolean ?: false

            fields.add(EntityFieldInfo(
                name = property.simpleName.asString(),
                type = property.type.toTypeName(),
                columnName = columnName.takeIf { it.isNotEmpty() } ?: property.simpleName.asString(),
                isPrimaryKey = isPrimaryKey,
                autoGenerate = autoGenerate,
                indexed = indexed
            ))
        }

        // Build indices list
        val indexedFields = fields.filter { it.indexed && !it.isPrimaryKey }
        val indices = if (indexedFields.isNotEmpty()) {
            indexedFields.map { "Index(value = [\"${it.columnName}\"])" }.joinToString(", ")
        } else null

        // Generate Entity class
        val classBuilder = TypeSpec.classBuilder(entityName)
            .addModifiers(KModifier.DATA)
            .addAnnotation(
                AnnotationSpec.builder(ClassName("androidx.room", "Entity"))
                    .addMember("tableName = %S", tableName)
                    .apply {
                        if (indices != null) {
                            addMember("indices = [$indices]")
                        }
                    }
                    .build()
            )
            .addKdoc("""
                Generated Room Entity.

                Table: $tableName

                @see $specName
            """.trimIndent())

        val constructorBuilder = FunSpec.constructorBuilder()

        fields.forEach { field ->
            constructorBuilder.addParameter(field.name, field.type)

            val propertyBuilder = PropertySpec.builder(field.name, field.type)
                .initializer(field.name)

            if (field.isPrimaryKey) {
                propertyBuilder.addAnnotation(
                    AnnotationSpec.builder(ClassName("androidx.room", "PrimaryKey"))
                        .apply {
                            if (field.autoGenerate) {
                                addMember("autoGenerate = true")
                            }
                        }
                        .build()
                )
            }

            if (field.columnName != field.name) {
                propertyBuilder.addAnnotation(
                    AnnotationSpec.builder(ClassName("androidx.room", "ColumnInfo"))
                        .addMember("name = %S", field.columnName)
                        .build()
                )
            }

            classBuilder.addProperty(propertyBuilder.build())
        }

        classBuilder.primaryConstructor(constructorBuilder.build())

        // Add mapping functions if entity class is specified
        if (entityType != null && entityType.declaration.qualifiedName?.asString() != "kotlin.Any") {
            val domainTypeName = entityType.toTypeName()

            classBuilder.addFunction(
                FunSpec.builder("toDomain")
                    .returns(domainTypeName)
                    .addStatement("return %T(", domainTypeName)
                    .apply {
                        fields.forEachIndexed { index, field ->
                            val suffix = if (index < fields.size - 1) "," else ""
                            addStatement("    ${field.name} = ${field.name}$suffix")
                        }
                    }
                    .addStatement(")")
                    .build()
            )

            classBuilder.addType(
                TypeSpec.companionObjectBuilder()
                    .addFunction(
                        FunSpec.builder("fromDomain")
                            .addParameter("domain", domainTypeName)
                            .returns(ClassName(packageName, entityName))
                            .addStatement("return %T(", ClassName(packageName, entityName))
                            .apply {
                                fields.forEachIndexed { index, field ->
                                    val suffix = if (index < fields.size - 1) "," else ""
                                    addStatement("    ${field.name} = domain.${field.name}$suffix")
                                }
                            }
                            .addStatement(")")
                            .build()
                    )
                    .build()
            )
        }

        val fileSpec = FileSpec.builder(packageName, entityName)
            .addType(classBuilder.build())
            .build()

        fileSpec.writeTo(codeGenerator, Dependencies(true, classDeclaration.containingFile!!))
        log("Generated RoomEntity: $entityName")
    }

    private fun generateDao(classDeclaration: KSClassDeclaration) {
        val packageName = classDeclaration.packageName.asString()
        val specName = classDeclaration.simpleName.asString()

        val annotation = classDeclaration.annotations.find {
            it.shortName.asString() == "GenerateDao"
        } ?: return

        val entityType = annotation.arguments.find { it.name?.asString() == "entityClass" }
            ?.value as? KSType

        val daoName = (annotation.arguments.find { it.name?.asString() == "name" }
            ?.value as? String)?.takeIf { it.isNotEmpty() }
            ?: specName.removeSuffix("Spec").removeSuffix("Dao")

        val className = "${daoName}Dao"

        val interfaceBuilder = TypeSpec.interfaceBuilder(className)
            .addAnnotation(ClassName("androidx.room", "Dao"))
            .addKdoc("""
                Generated Room DAO.

                Provides database operations for ${entityType?.declaration?.simpleName?.asString() ?: "entity"}.

                @see $specName
            """.trimIndent())

        // Process DAO methods
        classDeclaration.getAllFunctions()
            .filter { it.simpleName.asString() !in listOf("equals", "hashCode", "toString") }
            .forEach { function ->
                val funBuilder = FunSpec.builder(function.simpleName.asString())
                    .addModifiers(KModifier.ABSTRACT)
                    .returns(function.returnType?.toTypeName() ?: UNIT)

                if (function.modifiers.contains(Modifier.SUSPEND)) {
                    funBuilder.addModifiers(KModifier.SUSPEND)
                }

                function.parameters.forEach { param ->
                    funBuilder.addParameter(
                        param.name?.asString() ?: "",
                        param.type.toTypeName()
                    )
                }

                // Add Room annotations based on custom annotations
                when {
                    function.annotations.any { it.shortName.asString() == "DaoQuery" } -> {
                        val query = function.annotations
                            .find { it.shortName.asString() == "DaoQuery" }
                            ?.arguments?.find { it.name?.asString() == "value" }
                            ?.value as? String ?: ""

                        funBuilder.addAnnotation(
                            AnnotationSpec.builder(ClassName("androidx.room", "Query"))
                                .addMember("%S", query)
                                .build()
                        )
                    }
                    function.annotations.any { it.shortName.asString() == "DaoInsert" } -> {
                        val onConflict = function.annotations
                            .find { it.shortName.asString() == "DaoInsert" }
                            ?.arguments?.find { it.name?.asString() == "onConflict" }
                            ?.value?.toString() ?: "ABORT"

                        funBuilder.addAnnotation(
                            AnnotationSpec.builder(ClassName("androidx.room", "Insert"))
                                .addMember("onConflict = OnConflictStrategy.$onConflict")
                                .build()
                        )
                    }
                    function.annotations.any { it.shortName.asString() == "DaoUpdate" } -> {
                        funBuilder.addAnnotation(ClassName("androidx.room", "Update"))
                    }
                    function.annotations.any { it.shortName.asString() == "DaoDelete" } -> {
                        funBuilder.addAnnotation(ClassName("androidx.room", "Delete"))
                    }
                }

                interfaceBuilder.addFunction(funBuilder.build())
            }

        val fileSpec = FileSpec.builder(packageName, className)
            .addImport("androidx.room", "OnConflictStrategy")
            .addType(interfaceBuilder.build())
            .build()

        fileSpec.writeTo(codeGenerator, Dependencies(true, classDeclaration.containingFile!!))
        log("Generated DAO: $className")
    }

    private data class DtoFieldInfo(
        val name: String,
        val type: TypeName,
        val mappedTo: String,
        val transformer: String,
        val jsonName: String
    )

    private data class EntityFieldInfo(
        val name: String,
        val type: TypeName,
        val columnName: String,
        val isPrimaryKey: Boolean,
        val autoGenerate: Boolean,
        val indexed: Boolean
    )
}

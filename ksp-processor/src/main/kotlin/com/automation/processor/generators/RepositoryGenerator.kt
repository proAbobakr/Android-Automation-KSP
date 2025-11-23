package com.automation.processor.generators

import com.automation.annotations.repository.*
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
 * KSP Generator for Repository pattern implementation.
 *
 * Processes @GenerateRepository and @GenerateSimpleRepository annotations and generates:
 * - Repository interface
 * - Repository implementation with caching strategies
 * - Data source coordination logic
 *
 * ## Repository Pattern
 *
 * The Repository pattern provides an abstraction layer between the domain layer
 * and data sources. It:
 * - Centralizes data access logic
 * - Abstracts the data source (network, database, cache)
 * - Provides a clean API for the domain layer
 * - Handles caching and data synchronization
 */
class RepositoryGenerator(
    codeGenerator: CodeGenerator,
    logger: KSPLogger
) : BaseGenerator(codeGenerator, logger) {

    override fun process(resolver: Resolver): List<KSAnnotated> {
        val deferredSymbols = mutableListOf<KSAnnotated>()

        // Process @GenerateRepository
        resolver.getSymbolsWithAnnotation(GenerateRepository::class.qualifiedName!!)
            .filterIsInstance<KSClassDeclaration>()
            .forEach { classDeclaration ->
                if (classDeclaration.containingFile == null) {
                    deferredSymbols.add(classDeclaration)
                    return@forEach
                }
                try {
                    generateRepository(classDeclaration)
                } catch (e: Exception) {
                    error("Failed to generate Repository for ${classDeclaration.simpleName.asString()}: ${e.message}")
                }
            }

        // Process @GenerateSimpleRepository
        resolver.getSymbolsWithAnnotation(GenerateSimpleRepository::class.qualifiedName!!)
            .filterIsInstance<KSClassDeclaration>()
            .forEach { classDeclaration ->
                if (classDeclaration.containingFile == null) {
                    deferredSymbols.add(classDeclaration)
                    return@forEach
                }
                try {
                    generateSimpleRepository(classDeclaration)
                } catch (e: Exception) {
                    error("Failed to generate SimpleRepository for ${classDeclaration.simpleName.asString()}: ${e.message}")
                }
            }

        return deferredSymbols
    }

    private fun generateRepository(classDeclaration: KSClassDeclaration) {
        val packageName = classDeclaration.packageName.asString()
        val specName = classDeclaration.simpleName.asString()

        val annotation = classDeclaration.annotations.find {
            it.shortName.asString() == "GenerateRepository"
        } ?: return

        val repoName = (annotation.arguments.find { it.name?.asString() == "name" }
            ?.value as? String)?.takeIf { it.isNotEmpty() }
            ?: specName.removeSuffix("Spec").removeSuffix("Repository")

        val remoteDataSourceType = annotation.arguments.find { it.name?.asString() == "remoteDataSource" }
            ?.value as? KSType

        val localDataSourceType = annotation.arguments.find { it.name?.asString() == "localDataSource" }
            ?.value as? KSType

        // Extract methods with their cache strategies
        val methods = mutableListOf<RepositoryMethodInfo>()

        classDeclaration.getAllFunctions()
            .filter { it.simpleName.asString() !in listOf("equals", "hashCode", "toString") }
            .forEach { function ->
                val methodAnnotation = function.annotations.find {
                    it.shortName.asString() == "RepositoryMethod"
                }

                val cacheStrategy = methodAnnotation?.arguments
                    ?.find { it.name?.asString() == "cacheStrategy" }
                    ?.value?.toString() ?: "NETWORK_FIRST"

                val cacheTimeout = methodAnnotation?.arguments
                    ?.find { it.name?.asString() == "cacheTimeout" }
                    ?.value as? Long ?: 300_000L

                methods.add(RepositoryMethodInfo(
                    name = function.simpleName.asString(),
                    parameters = function.parameters.map { param ->
                        MethodParamInfo(
                            name = param.name?.asString() ?: "",
                            type = param.type.toTypeName()
                        )
                    },
                    returnType = function.returnType?.toTypeName() ?: UNIT,
                    isSuspend = function.modifiers.contains(Modifier.SUSPEND),
                    cacheStrategy = cacheStrategy,
                    cacheTimeout = cacheTimeout
                ))
            }

        val interfaceName = "${repoName}Repository"
        val implName = "${repoName}RepositoryImpl"

        // Generate interface
        generateRepositoryInterface(packageName, interfaceName, methods, classDeclaration)

        // Generate implementation
        generateRepositoryImpl(
            packageName = packageName,
            implName = implName,
            interfaceName = interfaceName,
            methods = methods,
            remoteDataSourceType = remoteDataSourceType,
            localDataSourceType = localDataSourceType,
            classDeclaration = classDeclaration
        )

        log("Generated Repository: $interfaceName and $implName")
    }

    private fun generateRepositoryInterface(
        packageName: String,
        interfaceName: String,
        methods: List<RepositoryMethodInfo>,
        classDeclaration: KSClassDeclaration
    ) {
        val interfaceBuilder = TypeSpec.interfaceBuilder(interfaceName)
            .addKdoc("""
                Generated Repository interface.

                Provides abstraction for data access operations.

                @see ${classDeclaration.simpleName.asString()}
            """.trimIndent())

        methods.forEach { method ->
            val funBuilder = FunSpec.builder(method.name)
                .addModifiers(KModifier.ABSTRACT)
                .returns(method.returnType)

            if (method.isSuspend) {
                funBuilder.addModifiers(KModifier.SUSPEND)
            }

            method.parameters.forEach { param ->
                funBuilder.addParameter(param.name, param.type)
            }

            interfaceBuilder.addFunction(funBuilder.build())
        }

        val fileSpec = FileSpec.builder(packageName, interfaceName)
            .addType(interfaceBuilder.build())
            .build()

        fileSpec.writeTo(codeGenerator, Dependencies(true, classDeclaration.containingFile!!))
    }

    private fun generateRepositoryImpl(
        packageName: String,
        implName: String,
        interfaceName: String,
        methods: List<RepositoryMethodInfo>,
        remoteDataSourceType: KSType?,
        localDataSourceType: KSType?,
        classDeclaration: KSClassDeclaration
    ) {
        val classBuilder = TypeSpec.classBuilder(implName)
            .addSuperinterface(ClassName(packageName, interfaceName))
            .addKdoc("""
                Generated Repository implementation with caching support.

                Handles data source coordination and caching strategies.

                @see $interfaceName
            """.trimIndent())

        val constructorBuilder = FunSpec.constructorBuilder()

        // Add remote data source
        if (remoteDataSourceType != null && remoteDataSourceType.declaration.qualifiedName?.asString() != "kotlin.Any") {
            val remoteTypeName = remoteDataSourceType.toTypeName()
            constructorBuilder.addParameter("remoteDataSource", remoteTypeName)
            classBuilder.addProperty(
                PropertySpec.builder("remoteDataSource", remoteTypeName)
                    .addModifiers(KModifier.PRIVATE)
                    .initializer("remoteDataSource")
                    .build()
            )
        }

        // Add local data source
        if (localDataSourceType != null && localDataSourceType.declaration.qualifiedName?.asString() != "kotlin.Any") {
            val localTypeName = localDataSourceType.toTypeName()
            constructorBuilder.addParameter("localDataSource", localTypeName)
            classBuilder.addProperty(
                PropertySpec.builder("localDataSource", localTypeName)
                    .addModifiers(KModifier.PRIVATE)
                    .initializer("localDataSource")
                    .build()
            )
        }

        classBuilder.primaryConstructor(constructorBuilder.build())

        // Generate method implementations
        methods.forEach { method ->
            val funBuilder = FunSpec.builder(method.name)
                .addModifiers(KModifier.OVERRIDE)
                .returns(method.returnType)

            if (method.isSuspend) {
                funBuilder.addModifiers(KModifier.SUSPEND)
            }

            method.parameters.forEach { param ->
                funBuilder.addParameter(param.name, param.type)
            }

            // Add implementation based on cache strategy
            funBuilder.addCode(generateCacheStrategyCode(method))

            classBuilder.addFunction(funBuilder.build())
        }

        val fileSpec = FileSpec.builder(packageName, implName)
            .addType(classBuilder.build())
            .build()

        fileSpec.writeTo(codeGenerator, Dependencies(true, classDeclaration.containingFile!!))
    }

    private fun generateCacheStrategyCode(method: RepositoryMethodInfo): CodeBlock {
        return buildCodeBlock {
            addStatement("// Cache Strategy: ${method.cacheStrategy}")
            addStatement("// Cache Timeout: ${method.cacheTimeout}ms")
            addStatement("// TODO: Implement ${method.cacheStrategy} caching logic")
            addStatement("throw NotImplementedError(%S)", "Implement repository method: ${method.name}")
        }
    }

    private fun generateSimpleRepository(classDeclaration: KSClassDeclaration) {
        val packageName = classDeclaration.packageName.asString()
        val specName = classDeclaration.simpleName.asString()

        val annotation = classDeclaration.annotations.find {
            it.shortName.asString() == "GenerateSimpleRepository"
        } ?: return

        val repoName = (annotation.arguments.find { it.name?.asString() == "name" }
            ?.value as? String)?.takeIf { it.isNotEmpty() }
            ?: specName.removeSuffix("Spec").removeSuffix("Repository")

        val remoteDataSourceType = annotation.arguments.find { it.name?.asString() == "remoteDataSource" }
            ?.value as? KSType

        // Extract methods
        val methods = classDeclaration.getAllFunctions()
            .filter { it.simpleName.asString() !in listOf("equals", "hashCode", "toString") }
            .map { function ->
                RepositoryMethodInfo(
                    name = function.simpleName.asString(),
                    parameters = function.parameters.map { param ->
                        MethodParamInfo(
                            name = param.name?.asString() ?: "",
                            type = param.type.toTypeName()
                        )
                    },
                    returnType = function.returnType?.toTypeName() ?: UNIT,
                    isSuspend = function.modifiers.contains(Modifier.SUSPEND),
                    cacheStrategy = "NETWORK_ONLY",
                    cacheTimeout = 0
                )
            }.toList()

        val interfaceName = "${repoName}Repository"
        val implName = "${repoName}RepositoryImpl"

        // Generate interface
        generateRepositoryInterface(packageName, interfaceName, methods, classDeclaration)

        // Generate simple implementation (no caching)
        val classBuilder = TypeSpec.classBuilder(implName)
            .addSuperinterface(ClassName(packageName, interfaceName))
            .addKdoc("Generated simple Repository implementation (network only, no caching).")

        val constructorBuilder = FunSpec.constructorBuilder()

        if (remoteDataSourceType != null && remoteDataSourceType.declaration.qualifiedName?.asString() != "kotlin.Any") {
            val remoteTypeName = remoteDataSourceType.toTypeName()
            constructorBuilder.addParameter("api", remoteTypeName)
            classBuilder.addProperty(
                PropertySpec.builder("api", remoteTypeName)
                    .addModifiers(KModifier.PRIVATE)
                    .initializer("api")
                    .build()
            )
        }

        classBuilder.primaryConstructor(constructorBuilder.build())

        methods.forEach { method ->
            val funBuilder = FunSpec.builder(method.name)
                .addModifiers(KModifier.OVERRIDE)
                .returns(method.returnType)

            if (method.isSuspend) {
                funBuilder.addModifiers(KModifier.SUSPEND)
            }

            method.parameters.forEach { param ->
                funBuilder.addParameter(param.name, param.type)
            }

            funBuilder.addStatement("// TODO: Implement API call")
            funBuilder.addStatement("throw NotImplementedError(%S)", "Implement repository method: ${method.name}")

            classBuilder.addFunction(funBuilder.build())
        }

        val fileSpec = FileSpec.builder(packageName, implName)
            .addType(classBuilder.build())
            .build()

        fileSpec.writeTo(codeGenerator, Dependencies(true, classDeclaration.containingFile!!))
        log("Generated SimpleRepository: $interfaceName and $implName")
    }

    private data class RepositoryMethodInfo(
        val name: String,
        val parameters: List<MethodParamInfo>,
        val returnType: TypeName,
        val isSuspend: Boolean,
        val cacheStrategy: String,
        val cacheTimeout: Long
    )

    private data class MethodParamInfo(
        val name: String,
        val type: TypeName
    )
}

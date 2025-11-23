package com.automation.processor.generators

import com.automation.annotations.di.*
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
 * KSP Generator for Koin Dependency Injection modules.
 *
 * Processes annotations:
 * - @GenerateKoinModule: Generates a Koin module
 * - @Singleton: Registers as singleton
 * - @Factory: Registers as factory
 * - @InjectViewModel: Registers ViewModel
 * - @CollectModules: Aggregates all modules
 *
 * ## Koin + KSP Integration
 *
 * This generator creates:
 * - Koin module definitions
 * - Automatic constructor injection analysis
 * - Qualifier support for named dependencies
 * - ViewModel registration
 */
class KoinGenerator(
    codeGenerator: CodeGenerator,
    logger: KSPLogger
) : BaseGenerator(codeGenerator, logger) {

    private val collectedSingletons = mutableListOf<DependencyInfo>()
    private val collectedFactories = mutableListOf<DependencyInfo>()
    private val collectedViewModels = mutableListOf<DependencyInfo>()
    private val generatedModules = mutableListOf<String>()

    override fun process(resolver: Resolver): List<KSAnnotated> {
        val deferredSymbols = mutableListOf<KSAnnotated>()

        // Collect @Singleton
        resolver.getSymbolsWithAnnotation(Singleton::class.qualifiedName!!)
            .filterIsInstance<KSClassDeclaration>()
            .forEach { classDeclaration ->
                if (classDeclaration.containingFile == null) {
                    deferredSymbols.add(classDeclaration)
                    return@forEach
                }
                collectSingleton(classDeclaration)
            }

        // Collect @Factory
        resolver.getSymbolsWithAnnotation(Factory::class.qualifiedName!!)
            .filterIsInstance<KSClassDeclaration>()
            .forEach { classDeclaration ->
                if (classDeclaration.containingFile == null) {
                    deferredSymbols.add(classDeclaration)
                    return@forEach
                }
                collectFactory(classDeclaration)
            }

        // Collect @InjectViewModel
        resolver.getSymbolsWithAnnotation(InjectViewModel::class.qualifiedName!!)
            .filterIsInstance<KSClassDeclaration>()
            .forEach { classDeclaration ->
                if (classDeclaration.containingFile == null) {
                    deferredSymbols.add(classDeclaration)
                    return@forEach
                }
                collectViewModel(classDeclaration)
            }

        // Process @GenerateKoinModule
        resolver.getSymbolsWithAnnotation(GenerateKoinModule::class.qualifiedName!!)
            .filterIsInstance<KSClassDeclaration>()
            .forEach { classDeclaration ->
                if (classDeclaration.containingFile == null) {
                    deferredSymbols.add(classDeclaration)
                    return@forEach
                }
                try {
                    generateKoinModule(classDeclaration)
                } catch (e: Exception) {
                    error("Failed to generate KoinModule for ${classDeclaration.simpleName.asString()}: ${e.message}")
                }
            }

        // Process @CollectModules
        resolver.getSymbolsWithAnnotation(CollectModules::class.qualifiedName!!)
            .filterIsInstance<KSClassDeclaration>()
            .forEach { classDeclaration ->
                if (classDeclaration.containingFile == null) {
                    deferredSymbols.add(classDeclaration)
                    return@forEach
                }
                try {
                    generateModuleCollector(classDeclaration)
                } catch (e: Exception) {
                    error("Failed to generate ModuleCollector for ${classDeclaration.simpleName.asString()}: ${e.message}")
                }
            }

        return deferredSymbols
    }

    private fun collectSingleton(classDeclaration: KSClassDeclaration) {
        val annotation = classDeclaration.annotations.find {
            it.shortName.asString() == "Singleton"
        } ?: return

        val binds = annotation.arguments.find { it.name?.asString() == "binds" }
            ?.value as? List<*> ?: emptyList<Any>()

        val qualifier = annotation.arguments.find { it.name?.asString() == "qualifier" }
            ?.value as? String ?: ""

        val createdAtStart = annotation.arguments.find { it.name?.asString() == "createdAtStart" }
            ?.value as? Boolean ?: false

        val dependencies = extractConstructorDependencies(classDeclaration)

        collectedSingletons.add(DependencyInfo(
            className = classDeclaration.toClassName(),
            packageName = classDeclaration.packageName.asString(),
            binds = binds.filterIsInstance<KSType>().map { it.toTypeName() },
            qualifier = qualifier,
            createdAtStart = createdAtStart,
            dependencies = dependencies,
            containingFile = classDeclaration.containingFile!!
        ))

        log("Collected Singleton: ${classDeclaration.simpleName.asString()}")
    }

    private fun collectFactory(classDeclaration: KSClassDeclaration) {
        val annotation = classDeclaration.annotations.find {
            it.shortName.asString() == "Factory"
        } ?: return

        val binds = annotation.arguments.find { it.name?.asString() == "binds" }
            ?.value as? List<*> ?: emptyList<Any>()

        val qualifier = annotation.arguments.find { it.name?.asString() == "qualifier" }
            ?.value as? String ?: ""

        val dependencies = extractConstructorDependencies(classDeclaration)

        collectedFactories.add(DependencyInfo(
            className = classDeclaration.toClassName(),
            packageName = classDeclaration.packageName.asString(),
            binds = binds.filterIsInstance<KSType>().map { it.toTypeName() },
            qualifier = qualifier,
            createdAtStart = false,
            dependencies = dependencies,
            containingFile = classDeclaration.containingFile!!
        ))

        log("Collected Factory: ${classDeclaration.simpleName.asString()}")
    }

    private fun collectViewModel(classDeclaration: KSClassDeclaration) {
        val annotation = classDeclaration.annotations.find {
            it.shortName.asString() == "InjectViewModel"
        } ?: return

        val qualifier = annotation.arguments.find { it.name?.asString() == "qualifier" }
            ?.value as? String ?: ""

        val dependencies = extractConstructorDependencies(classDeclaration)

        collectedViewModels.add(DependencyInfo(
            className = classDeclaration.toClassName(),
            packageName = classDeclaration.packageName.asString(),
            binds = emptyList(),
            qualifier = qualifier,
            createdAtStart = false,
            dependencies = dependencies,
            containingFile = classDeclaration.containingFile!!
        ))

        log("Collected ViewModel: ${classDeclaration.simpleName.asString()}")
    }

    private fun extractConstructorDependencies(classDeclaration: KSClassDeclaration): List<ConstructorDependency> {
        val constructor = classDeclaration.primaryConstructor ?: return emptyList()

        return constructor.parameters.map { param ->
            val qualifier = param.annotations.find { it.shortName.asString() == "Qualifier" }
                ?.arguments?.find { it.name?.asString() == "name" }
                ?.value as? String

            ConstructorDependency(
                name = param.name?.asString() ?: "",
                type = param.type.toTypeName(),
                qualifier = qualifier
            )
        }
    }

    private fun generateKoinModule(classDeclaration: KSClassDeclaration) {
        val packageName = classDeclaration.packageName.asString()

        val annotation = classDeclaration.annotations.find {
            it.shortName.asString() == "GenerateKoinModule"
        } ?: return

        val moduleName = annotation.arguments.find { it.name?.asString() == "moduleName" }
            ?.value as? String ?: "generatedModule"

        val includes = annotation.arguments.find { it.name?.asString() == "includes" }
            ?.value as? List<*> ?: emptyList<String>()

        generatedModules.add("$packageName.$moduleName")

        val fileBuilder = FileSpec.builder(packageName, moduleName)
            .addImport("org.koin.dsl", "module")
            .addImport("org.koin.core.module", "Module")

        // Filter dependencies for this module's package
        val moduleSingletons = collectedSingletons.filter { it.packageName == packageName }
        val moduleFactories = collectedFactories.filter { it.packageName == packageName }
        val moduleViewModels = collectedViewModels.filter { it.packageName == packageName }

        // Collect all originating files
        val originatingFiles = mutableListOf(classDeclaration.containingFile!!)
        originatingFiles.addAll(moduleSingletons.map { it.containingFile })
        originatingFiles.addAll(moduleFactories.map { it.containingFile })
        originatingFiles.addAll(moduleViewModels.map { it.containingFile })

        val moduleBuilder = PropertySpec.builder(moduleName, ClassName("org.koin.core.module", "Module"))
            .initializer(buildCodeBlock {
                addStatement("module {")
                indent()

                // Add includes
                includes.filterIsInstance<String>().forEach { include ->
                    addStatement("includes($include)")
                }

                // Add singletons
                moduleSingletons.forEach { dep ->
                    addSingletonStatement(this, dep)
                }

                // Add factories
                moduleFactories.forEach { dep ->
                    addFactoryStatement(this, dep)
                }

                // Add ViewModels
                moduleViewModels.forEach { dep ->
                    addViewModelStatement(this, dep)
                }

                unindent()
                addStatement("}")
            })
            .addKdoc("""
                Generated Koin Module: $moduleName

                Singletons: ${moduleSingletons.size}
                Factories: ${moduleFactories.size}
                ViewModels: ${moduleViewModels.size}
            """.trimIndent())

        fileBuilder.addProperty(moduleBuilder.build())
        fileBuilder.build().writeTo(codeGenerator, Dependencies(true, *originatingFiles.toTypedArray()))
        log("Generated KoinModule: $moduleName")
    }

    private fun addSingletonStatement(builder: CodeBlock.Builder, dep: DependencyInfo) {
        val getStatements = dep.dependencies.map { d ->
            if (d.qualifier != null) "get(named(\"${d.qualifier}\"))" else "get()"
        }.joinToString(", ")

        if (dep.binds.isNotEmpty()) {
            dep.binds.forEach { bindType ->
                if (dep.qualifier.isNotEmpty()) {
                    builder.addStatement("single<\$T>(named(%S)%L) { %T($getStatements) }",
                        bindType,
                        dep.qualifier,
                        if (dep.createdAtStart) ", createdAtStart = true" else "",
                        dep.className
                    )
                } else {
                    builder.addStatement("single<\$T>(%L) { %T($getStatements) }",
                        bindType,
                        if (dep.createdAtStart) "createdAtStart = true" else "",
                        dep.className
                    )
                }
            }
        } else {
            if (dep.qualifier.isNotEmpty()) {
                builder.addStatement("single(named(%S)%L) { %T($getStatements) }",
                    dep.qualifier,
                    if (dep.createdAtStart) ", createdAtStart = true" else "",
                    dep.className
                )
            } else {
                builder.addStatement("single%L { %T($getStatements) }",
                    if (dep.createdAtStart) "(createdAtStart = true)" else "",
                    dep.className
                )
            }
        }
    }

    private fun addFactoryStatement(builder: CodeBlock.Builder, dep: DependencyInfo) {
        val getStatements = dep.dependencies.map { d ->
            if (d.qualifier != null) "get(named(\"${d.qualifier}\"))" else "get()"
        }.joinToString(", ")

        if (dep.binds.isNotEmpty()) {
            dep.binds.forEach { bindType ->
                if (dep.qualifier.isNotEmpty()) {
                    builder.addStatement("factory<\$T>(named(%S)) { %T($getStatements) }",
                        bindType, dep.qualifier, dep.className)
                } else {
                    builder.addStatement("factory<\$T> { %T($getStatements) }",
                        bindType, dep.className)
                }
            }
        } else {
            if (dep.qualifier.isNotEmpty()) {
                builder.addStatement("factory(named(%S)) { %T($getStatements) }",
                    dep.qualifier, dep.className)
            } else {
                builder.addStatement("factory { %T($getStatements) }", dep.className)
            }
        }
    }

    private fun addViewModelStatement(builder: CodeBlock.Builder, dep: DependencyInfo) {
        val getStatements = dep.dependencies.map { d ->
            if (d.qualifier != null) "get(named(\"${d.qualifier}\"))" else "get()"
        }.joinToString(", ")

        if (dep.qualifier.isNotEmpty()) {
            builder.addStatement("viewModel(named(%S)) { %T($getStatements) }",
                dep.qualifier, dep.className)
        } else {
            builder.addStatement("viewModel { %T($getStatements) }", dep.className)
        }
    }

    private fun generateModuleCollector(classDeclaration: KSClassDeclaration) {
        val packageName = classDeclaration.packageName.asString()
        val fileName = "GeneratedModules"

        val fileBuilder = FileSpec.builder(packageName, fileName)
            .addImport("org.koin.core.module", "Module")

        val listType = ClassName("kotlin.collections", "List")
            .parameterizedBy(ClassName("org.koin.core.module", "Module"))

        val moduleListBuilder = PropertySpec.builder("generatedModules", listType)
            .initializer(buildCodeBlock {
                addStatement("listOf(")
                indent()
                generatedModules.forEachIndexed { index, module ->
                    val suffix = if (index < generatedModules.size - 1) "," else ""
                    addStatement("$module$suffix")
                }
                unindent()
                addStatement(")")
            })
            .addKdoc("""
                Aggregated list of all generated Koin modules.

                Use this in your Application class:
                ```kotlin
                startKoin {
                    modules(generatedModules)
                }
                ```
            """.trimIndent())

        fileBuilder.addProperty(moduleListBuilder.build())
        fileBuilder.build().writeTo(codeGenerator, Dependencies(true, classDeclaration.containingFile!!))
        log("Generated ModuleCollector: $fileName")
    }

    private data class DependencyInfo(
        val className: ClassName,
        val packageName: String,
        val binds: List<TypeName>,
        val qualifier: String,
        val createdAtStart: Boolean,
        val dependencies: List<ConstructorDependency>,
        val containingFile: KSFile
    )

    private data class ConstructorDependency(
        val name: String,
        val type: TypeName,
        val qualifier: String?
    )
}

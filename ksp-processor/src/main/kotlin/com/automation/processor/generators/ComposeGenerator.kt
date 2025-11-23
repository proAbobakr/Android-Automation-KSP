package com.automation.processor.generators

import com.automation.annotations.compose.*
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
 * KSP Generator for Jetpack Compose components.
 *
 * Processes annotations:
 * - @GenerateScreen: Generates Compose screens with navigation
 * - @GenerateNavGraph: Generates navigation graphs
 * - @GenerateComponent: Generates Compose components
 *
 * ## Jetpack Compose + KSP
 *
 * This generator creates:
 * - Composable screen functions
 * - Navigation route definitions
 * - ViewModel integration with Koin
 * - State collection patterns
 * - Preview functions
 */
class ComposeGenerator(
    codeGenerator: CodeGenerator,
    logger: KSPLogger
) : BaseGenerator(codeGenerator, logger) {

    override fun process(resolver: Resolver): List<KSAnnotated> {
        val deferredSymbols = mutableListOf<KSAnnotated>()

        // Process @GenerateScreen
        resolver.getSymbolsWithAnnotation(GenerateScreen::class.qualifiedName!!)
            .filterIsInstance<KSClassDeclaration>()
            .forEach { classDeclaration ->
                if (classDeclaration.containingFile == null) {
                    deferredSymbols.add(classDeclaration)
                    return@forEach
                }
                try {
                    generateScreen(classDeclaration)
                } catch (e: Exception) {
                    error("Failed to generate Screen for ${classDeclaration.simpleName.asString()}: ${e.message}")
                }
            }

        // Process @GenerateNavGraph
        resolver.getSymbolsWithAnnotation(GenerateNavGraph::class.qualifiedName!!)
            .filterIsInstance<KSClassDeclaration>()
            .forEach { classDeclaration ->
                if (classDeclaration.containingFile == null) {
                    deferredSymbols.add(classDeclaration)
                    return@forEach
                }
                try {
                    generateNavGraph(classDeclaration)
                } catch (e: Exception) {
                    error("Failed to generate NavGraph for ${classDeclaration.simpleName.asString()}: ${e.message}")
                }
            }

        // Process @GenerateComponent
        resolver.getSymbolsWithAnnotation(GenerateComponent::class.qualifiedName!!)
            .filterIsInstance<KSClassDeclaration>()
            .forEach { classDeclaration ->
                if (classDeclaration.containingFile == null) {
                    deferredSymbols.add(classDeclaration)
                    return@forEach
                }
                try {
                    generateComponent(classDeclaration)
                } catch (e: Exception) {
                    error("Failed to generate Component for ${classDeclaration.simpleName.asString()}: ${e.message}")
                }
            }

        return deferredSymbols
    }

    private fun generateScreen(classDeclaration: KSClassDeclaration) {
        val packageName = classDeclaration.packageName.asString()
        val specName = classDeclaration.simpleName.asString()

        val annotation = classDeclaration.annotations.find {
            it.shortName.asString() == "GenerateScreen"
        } ?: return

        val route = annotation.arguments.find { it.name?.asString() == "route" }
            ?.value as? String ?: specName.lowercase().removeSuffix("spec")

        val viewModelType = annotation.arguments.find { it.name?.asString() == "viewModelClass" }
            ?.value as? KSType

        val generatePreview = annotation.arguments.find { it.name?.asString() == "generatePreview" }
            ?.value as? Boolean ?: true

        val screenName = specName.removeSuffix("Spec").removeSuffix("Screen")
        val screenFileName = "${screenName}Screen"

        val fileBuilder = FileSpec.builder(packageName, screenFileName)
            .addImport("androidx.compose.runtime", "Composable", "getValue", "LaunchedEffect")
            .addImport("androidx.lifecycle.compose", "collectAsStateWithLifecycle")
            .addImport("org.koin.androidx.compose", "koinViewModel")

        // Generate Route object
        val routeObjectBuilder = TypeSpec.objectBuilder("${screenName}Route")
            .addProperty(
                PropertySpec.builder("route", STRING)
                    .addModifiers(KModifier.CONST)
                    .initializer("%S", route)
                    .build()
            )
            .addKdoc("Navigation route for $screenName screen.")

        fileBuilder.addType(routeObjectBuilder.build())

        // Generate Screen composable
        val screenFunBuilder = FunSpec.builder(screenFileName)
            .addAnnotation(ClassName("androidx.compose.runtime", "Composable"))
            .addKdoc("""
                Generated Compose Screen: $screenFileName

                Route: $route
                ViewModel: ${viewModelType?.declaration?.simpleName?.asString() ?: "None"}

                @see $specName
            """.trimIndent())

        // Add ViewModel parameter if specified
        if (viewModelType != null && viewModelType.declaration.qualifiedName?.asString() != "kotlin.Any") {
            val vmTypeName = viewModelType.toTypeName()
            screenFunBuilder.addParameter(
                ParameterSpec.builder("viewModel", vmTypeName)
                    .defaultValue("koinViewModel()")
                    .build()
            )
        }

        // Add navigation callback
        screenFunBuilder.addParameter(
            ParameterSpec.builder("onNavigate", LambdaTypeName.get(
                parameters = listOf(ParameterSpec.unnamed(STRING)),
                returnType = UNIT
            ))
                .defaultValue("{}")
                .build()
        )

        // Generate screen body
        if (viewModelType != null && viewModelType.declaration.qualifiedName?.asString() != "kotlin.Any") {
            screenFunBuilder.addCode(buildCodeBlock {
                addStatement("val state by viewModel.state.collectAsStateWithLifecycle()")
                addStatement("")
                addStatement("// Collect effects")
                addStatement("LaunchedEffect(Unit) {")
                indent()
                addStatement("viewModel.effects.collect { effect ->")
                indent()
                addStatement("// TODO: Handle effects")
                unindent()
                addStatement("}")
                unindent()
                addStatement("}")
                addStatement("")
                addStatement("${screenName}Content(")
                indent()
                addStatement("state = state,")
                addStatement("onIntent = viewModel::processIntent")
                unindent()
                addStatement(")")
            })
        } else {
            screenFunBuilder.addCode(buildCodeBlock {
                addStatement("${screenName}Content()")
            })
        }

        fileBuilder.addFunction(screenFunBuilder.build())

        // Generate Content composable (stateless)
        val contentFunBuilder = FunSpec.builder("${screenName}Content")
            .addAnnotation(ClassName("androidx.compose.runtime", "Composable"))
            .addModifiers(KModifier.PRIVATE)
            .addKdoc("Stateless content composable for $screenName screen.")

        if (viewModelType != null && viewModelType.declaration.qualifiedName?.asString() != "kotlin.Any") {
            // Try to infer state and intent types from ViewModel
            val vmName = viewModelType.declaration.simpleName.asString()
            val baseName = vmName.removeSuffix("ViewModel")

            contentFunBuilder.addParameter("state", ClassName(packageName, "${baseName}State"))
            contentFunBuilder.addParameter(
                "onIntent",
                LambdaTypeName.get(
                    parameters = listOf(ParameterSpec.unnamed(ClassName(packageName, "${baseName}Intent"))),
                    returnType = UNIT
                )
            )
        }

        contentFunBuilder.addCode(buildCodeBlock {
            addStatement("// TODO: Implement screen content")
        })

        fileBuilder.addFunction(contentFunBuilder.build())

        // Generate Preview if requested
        if (generatePreview) {
            val previewFunBuilder = FunSpec.builder("${screenName}Preview")
                .addAnnotation(ClassName("androidx.compose.runtime", "Composable"))
                .addAnnotation(ClassName("androidx.compose.ui.tooling.preview", "Preview"))
                .addModifiers(KModifier.PRIVATE)
                .addCode(buildCodeBlock {
                    addStatement("${screenName}Content(")
                    if (viewModelType != null && viewModelType.declaration.qualifiedName?.asString() != "kotlin.Any") {
                        val vmName = viewModelType.declaration.simpleName.asString()
                        val baseName = vmName.removeSuffix("ViewModel")
                        indent()
                        addStatement("state = ${baseName}State(), // TODO: Provide preview state")
                        addStatement("onIntent = {}")
                        unindent()
                    }
                    addStatement(")")
                })

            fileBuilder.addFunction(previewFunBuilder.build())
        }

        fileBuilder.build().writeTo(codeGenerator, Dependencies(true, classDeclaration.containingFile!!))
        log("Generated Screen: $screenFileName")
    }

    private fun generateNavGraph(classDeclaration: KSClassDeclaration) {
        val packageName = classDeclaration.packageName.asString()
        val specName = classDeclaration.simpleName.asString()

        val annotation = classDeclaration.annotations.find {
            it.shortName.asString() == "GenerateNavGraph"
        } ?: return

        val startDestination = annotation.arguments.find { it.name?.asString() == "startDestination" }
            ?.value as? String ?: "home"

        val graphName = (annotation.arguments.find { it.name?.asString() == "name" }
            ?.value as? String)?.takeIf { it.isNotEmpty() }
            ?: specName.removeSuffix("Spec").removeSuffix("NavGraph")

        val fileName = "${graphName}NavGraph"

        // Collect destinations
        val destinations = mutableListOf<String>()
        classDeclaration.getAllProperties().forEach { property ->
            if (property.annotations.any { it.shortName.asString() == "NavDestination" }) {
                destinations.add(property.simpleName.asString())
            }
        }

        val fileBuilder = FileSpec.builder(packageName, fileName)
            .addImport("androidx.navigation.compose", "NavGraphBuilder", "composable")
            .addImport("androidx.navigation", "NavHostController")

        // Generate NavGraph extension function
        val navGraphFunBuilder = FunSpec.builder(fileName.replaceFirstChar { it.lowercase() })
            .receiver(ClassName("androidx.navigation.compose", "NavGraphBuilder"))
            .addParameter("navController", ClassName("androidx.navigation", "NavHostController"))
            .addKdoc("""
                Generated Navigation Graph: $graphName

                Start Destination: $startDestination
                Destinations: ${destinations.joinToString(", ")}

                @see $specName
            """.trimIndent())
            .addCode(buildCodeBlock {
                destinations.forEach { dest ->
                    val screenName = dest.replaceFirstChar { it.uppercaseChar() }
                    addStatement("composable(${screenName}Route.route) {")
                    indent()
                    addStatement("${screenName}Screen(")
                    indent()
                    addStatement("onNavigate = { route -> navController.navigate(route) }")
                    unindent()
                    addStatement(")")
                    unindent()
                    addStatement("}")
                }
            })

        fileBuilder.addFunction(navGraphFunBuilder.build())

        // Generate startDestination constant
        fileBuilder.addProperty(
            PropertySpec.builder("${graphName.replaceFirstChar { it.lowercase() }}StartDestination", STRING)
                .addModifiers(KModifier.CONST)
                .initializer("%S", startDestination)
                .build()
        )

        fileBuilder.build().writeTo(codeGenerator, Dependencies(true, classDeclaration.containingFile!!))
        log("Generated NavGraph: $fileName")
    }

    private fun generateComponent(classDeclaration: KSClassDeclaration) {
        val packageName = classDeclaration.packageName.asString()
        val specName = classDeclaration.simpleName.asString()

        val annotation = classDeclaration.annotations.find {
            it.shortName.asString() == "GenerateComponent"
        } ?: return

        val componentName = (annotation.arguments.find { it.name?.asString() == "name" }
            ?.value as? String)?.takeIf { it.isNotEmpty() }
            ?: specName.removeSuffix("Spec")

        val generatePreview = annotation.arguments.find { it.name?.asString() == "generatePreview" }
            ?.value as? Boolean ?: true

        // Extract parameters
        val params = mutableListOf<ComponentParamInfo>()
        classDeclaration.getAllProperties().forEach { property ->
            val paramAnnotation = property.annotations.find { it.shortName.asString() == "ComponentParam" }
            val defaultValue = paramAnnotation?.arguments
                ?.find { it.name?.asString() == "defaultValue" }
                ?.value as? String ?: ""

            params.add(ComponentParamInfo(
                name = property.simpleName.asString(),
                type = property.type.toTypeName(),
                defaultValue = defaultValue
            ))
        }

        val fileBuilder = FileSpec.builder(packageName, componentName)
            .addImport("androidx.compose.runtime", "Composable")

        // Generate Component composable
        val componentFunBuilder = FunSpec.builder(componentName)
            .addAnnotation(ClassName("androidx.compose.runtime", "Composable"))
            .addKdoc("""
                Generated Compose Component: $componentName

                @see $specName
            """.trimIndent())

        params.forEach { param ->
            val paramBuilder = ParameterSpec.builder(param.name, param.type)
            if (param.defaultValue.isNotEmpty()) {
                paramBuilder.defaultValue(param.defaultValue)
            }
            componentFunBuilder.addParameter(paramBuilder.build())
        }

        componentFunBuilder.addCode(buildCodeBlock {
            addStatement("// TODO: Implement component content")
        })

        fileBuilder.addFunction(componentFunBuilder.build())

        // Generate Preview if requested
        if (generatePreview) {
            val previewFunBuilder = FunSpec.builder("${componentName}Preview")
                .addAnnotation(ClassName("androidx.compose.runtime", "Composable"))
                .addAnnotation(ClassName("androidx.compose.ui.tooling.preview", "Preview"))
                .addModifiers(KModifier.PRIVATE)
                .addCode(buildCodeBlock {
                    addStatement("$componentName(")
                    indent()
                    params.filter { it.defaultValue.isEmpty() }.forEachIndexed { index, param ->
                        val suffix = if (index < params.filter { it.defaultValue.isEmpty() }.size - 1) "," else ""
                        addStatement("${param.name} = TODO()$suffix // Provide preview value")
                    }
                    unindent()
                    addStatement(")")
                })

            fileBuilder.addFunction(previewFunBuilder.build())
        }

        fileBuilder.build().writeTo(codeGenerator, Dependencies(true, classDeclaration.containingFile!!))
        log("Generated Component: $componentName")
    }

    private data class ComponentParamInfo(
        val name: String,
        val type: TypeName,
        val defaultValue: String
    )
}

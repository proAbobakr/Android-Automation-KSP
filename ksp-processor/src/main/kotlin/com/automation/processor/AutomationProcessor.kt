package com.automation.processor

import com.automation.processor.generators.*
import com.google.devtools.ksp.processing.*
import com.google.devtools.ksp.symbol.KSAnnotated

/**
 * Main KSP Processor that orchestrates all code generation.
 *
 * This processor delegates to specialized generators for each annotation type:
 * - MVIGenerator: Handles @GenerateMVI annotations
 * - UseCaseGenerator: Handles @GenerateUseCase annotations
 * - RepositoryGenerator: Handles @GenerateRepository annotations
 * - DataLayerGenerator: Handles @GenerateApi, @GenerateDto, etc.
 * - ComposeGenerator: Handles @GenerateScreen, @GenerateNavGraph, etc.
 * - KoinGenerator: Handles @GenerateKoinModule, @Singleton, etc.
 * - DomainGenerator: Handles @GenerateEntity, @GenerateMapper, etc.
 */
class AutomationProcessor(
    private val codeGenerator: CodeGenerator,
    private val logger: KSPLogger,
    private val options: Map<String, String>
) : SymbolProcessor {

    private val generators = listOf(
        MVIGenerator(codeGenerator, logger),
        UseCaseGenerator(codeGenerator, logger),
        RepositoryGenerator(codeGenerator, logger),
        DataLayerGenerator(codeGenerator, logger),
        ComposeGenerator(codeGenerator, logger),
        KoinGenerator(codeGenerator, logger),
        DomainGenerator(codeGenerator, logger)
    )

    override fun process(resolver: Resolver): List<KSAnnotated> {
        logger.info("AutomationProcessor: Starting code generation...")

        val deferredSymbols = mutableListOf<KSAnnotated>()

        generators.forEach { generator ->
            try {
                val deferred = generator.process(resolver)
                deferredSymbols.addAll(deferred)
            } catch (e: Exception) {
                logger.error("Error in ${generator::class.simpleName}: ${e.message}")
            }
        }

        logger.info("AutomationProcessor: Code generation completed")
        return deferredSymbols
    }
}

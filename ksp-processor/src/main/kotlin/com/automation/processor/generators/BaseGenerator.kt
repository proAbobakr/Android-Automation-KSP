package com.automation.processor.generators

import com.google.devtools.ksp.processing.CodeGenerator
import com.google.devtools.ksp.processing.KSPLogger
import com.google.devtools.ksp.processing.Resolver
import com.google.devtools.ksp.symbol.KSAnnotated

/**
 * Base class for all code generators.
 *
 * Provides common functionality and utilities for KSP code generation.
 */
abstract class BaseGenerator(
    protected val codeGenerator: CodeGenerator,
    protected val logger: KSPLogger
) {
    /**
     * Process symbols and generate code.
     *
     * @param resolver The KSP resolver for accessing symbols
     * @return List of symbols that couldn't be processed and should be deferred
     */
    abstract fun process(resolver: Resolver): List<KSAnnotated>

    /**
     * Get the package name from a qualified name.
     */
    protected fun getPackageName(qualifiedName: String): String {
        return qualifiedName.substringBeforeLast(".", "")
    }

    /**
     * Get the simple name from a qualified name.
     */
    protected fun getSimpleName(qualifiedName: String): String {
        return qualifiedName.substringAfterLast(".")
    }

    /**
     * Log an info message.
     */
    protected fun log(message: String) {
        logger.info("${this::class.simpleName}: $message")
    }

    /**
     * Log a warning message.
     */
    protected fun warn(message: String) {
        logger.warn("${this::class.simpleName}: $message")
    }

    /**
     * Log an error message.
     */
    protected fun error(message: String) {
        logger.error("${this::class.simpleName}: $message")
    }
}

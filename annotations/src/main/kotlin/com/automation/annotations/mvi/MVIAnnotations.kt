package com.automation.annotations.mvi

import kotlin.reflect.KClass

/**
 * KSP Annotation: Generates MVI (Model-View-Intent) architecture components.
 *
 * This annotation will generate:
 * - State data class
 * - Intent sealed interface
 * - Effect sealed interface (optional)
 * - ViewModel with MVI pattern
 *
 * @param stateName The name for the generated state class
 * @param generateEffects Whether to generate side effects handling
 *
 * Example usage:
 * ```kotlin
 * @GenerateMVI(
 *     stateName = "HomeState",
 *     generateEffects = true
 * )
 * interface HomeContract {
 *     @StateProperty val isLoading: Boolean
 *     @StateProperty val items: List<Item>
 *     @StateProperty val error: String?
 *
 *     @Intent fun loadItems()
 *     @Intent fun refreshItems()
 *     @Intent fun deleteItem(id: String)
 *
 *     @Effect fun navigateToDetail(id: String)
 *     @Effect fun showToast(message: String)
 * }
 * ```
 */
@Target(AnnotationTarget.CLASS)
@Retention(AnnotationRetention.SOURCE)
annotation class GenerateMVI(
    val stateName: String = "",
    val generateEffects: Boolean = true
)

/**
 * Marks a property declaration inside @GenerateMVI interface as a state property.
 * These properties will be included in the generated State data class.
 *
 * @param defaultValue The default value as a string expression (e.g., "emptyList()", "false", "null")
 */
@Target(AnnotationTarget.PROPERTY, AnnotationTarget.FUNCTION)
@Retention(AnnotationRetention.SOURCE)
annotation class StateProperty(
    val defaultValue: String = ""
)

/**
 * Marks a function as an Intent in the MVI pattern.
 * Will be added to the generated Intent sealed interface.
 */
@Target(AnnotationTarget.FUNCTION)
@Retention(AnnotationRetention.SOURCE)
annotation class Intent

/**
 * Marks a function as an Effect (side effect) in the MVI pattern.
 * Will be added to the generated Effect sealed interface.
 */
@Target(AnnotationTarget.FUNCTION)
@Retention(AnnotationRetention.SOURCE)
annotation class Effect

/**
 * Generates a complete MVI ViewModel from a simplified contract definition.
 *
 * @param contractClass The MVI contract interface class annotated with @GenerateMVI
 *
 * Example:
 * ```kotlin
 * @GenerateMVIViewModel(HomeContract::class)
 * abstract class HomeViewModel
 * ```
 */
@Target(AnnotationTarget.CLASS)
@Retention(AnnotationRetention.SOURCE)
annotation class GenerateMVIViewModel(
    val contractClass: KClass<*>
)

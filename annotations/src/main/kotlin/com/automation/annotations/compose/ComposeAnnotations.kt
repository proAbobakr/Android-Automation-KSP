package com.automation.annotations.compose

import kotlin.reflect.KClass

/**
 * KSP Annotation: Generates a Compose Screen with navigation integration.
 *
 * This annotation generates:
 * - Composable screen function
 * - Navigation route definition
 * - ViewModel injection with Koin
 * - State collection from ViewModel
 *
 * @param route The navigation route for this screen
 * @param viewModelClass The ViewModel class for this screen
 * @param generatePreview Whether to generate @Preview function
 *
 * Example:
 * ```kotlin
 * @GenerateScreen(
 *     route = "home",
 *     viewModelClass = HomeViewModel::class,
 *     generatePreview = true
 * )
 * interface HomeScreenSpec {
 *     @ScreenContent
 *     fun Content(
 *         state: HomeState,
 *         onIntent: (HomeIntent) -> Unit
 *     )
 * }
 * ```
 *
 * Generated:
 * ```kotlin
 * object HomeScreenRoute {
 *     const val route = "home"
 *
 *     fun NavGraphBuilder.homeScreen(
 *         onNavigate: (String) -> Unit
 *     ) {
 *         composable(route) {
 *             HomeScreen(onNavigate = onNavigate)
 *         }
 *     }
 * }
 *
 * @Composable
 * fun HomeScreen(
 *     viewModel: HomeViewModel = koinViewModel(),
 *     onNavigate: (String) -> Unit
 * ) {
 *     val state by viewModel.state.collectAsStateWithLifecycle()
 *
 *     LaunchedEffect(Unit) {
 *         viewModel.effects.collect { effect ->
 *             // Handle effects
 *         }
 *     }
 *
 *     HomeScreenContent(
 *         state = state,
 *         onIntent = viewModel::processIntent
 *     )
 * }
 * ```
 */
@Target(AnnotationTarget.CLASS)
@Retention(AnnotationRetention.SOURCE)
annotation class GenerateScreen(
    val route: String,
    val viewModelClass: KClass<*> = Any::class,
    val generatePreview: Boolean = true
)

/**
 * Marks the content composable function specification.
 */
@Target(AnnotationTarget.FUNCTION)
@Retention(AnnotationRetention.SOURCE)
annotation class ScreenContent

/**
 * Defines a navigation argument for the screen route.
 *
 * @param name The argument name
 * @param type The argument type
 * @param nullable Whether the argument is nullable
 * @param defaultValue Default value if nullable
 */
@Target(AnnotationTarget.VALUE_PARAMETER)
@Retention(AnnotationRetention.SOURCE)
annotation class NavArgument(
    val name: String = "",
    val type: NavType = NavType.STRING,
    val nullable: Boolean = false,
    val defaultValue: String = ""
)

enum class NavType {
    STRING,
    INT,
    LONG,
    FLOAT,
    BOOLEAN
}

/**
 * KSP Annotation: Generates a Compose Navigation graph.
 *
 * @param startDestination The initial destination route
 * @param name The navigation graph name
 *
 * Example:
 * ```kotlin
 * @GenerateNavGraph(
 *     startDestination = "home",
 *     name = "Main"
 * )
 * interface MainNavGraphSpec {
 *     @NavDestination val home: HomeScreenSpec
 *     @NavDestination val profile: ProfileScreenSpec
 *     @NavDestination val settings: SettingsScreenSpec
 * }
 * ```
 */
@Target(AnnotationTarget.CLASS)
@Retention(AnnotationRetention.SOURCE)
annotation class GenerateNavGraph(
    val startDestination: String,
    val name: String = ""
)

/**
 * Marks a screen as a destination in the navigation graph.
 */
@Target(AnnotationTarget.PROPERTY)
@Retention(AnnotationRetention.SOURCE)
annotation class NavDestination

/**
 * KSP Annotation: Generates a Composable component from specification.
 *
 * Example:
 * ```kotlin
 * @GenerateComponent(name = "UserCard")
 * interface UserCardSpec {
 *     @ComponentParam val user: User
 *     @ComponentParam val onClick: () -> Unit
 *     @ComponentParam(defaultValue = "false") val isSelected: Boolean
 * }
 * ```
 */
@Target(AnnotationTarget.CLASS)
@Retention(AnnotationRetention.SOURCE)
annotation class GenerateComponent(
    val name: String = "",
    val generatePreview: Boolean = true
)

/**
 * Marks a parameter for the generated component.
 *
 * @param defaultValue Default value expression as string
 */
@Target(AnnotationTarget.PROPERTY)
@Retention(AnnotationRetention.SOURCE)
annotation class ComponentParam(
    val defaultValue: String = ""
)

package com.automation.annotations.di

import kotlin.reflect.KClass

/**
 * KSP Annotation: Generates Koin module with all annotated dependencies.
 *
 * This is the main annotation that triggers Koin module generation.
 * Place it on an object or interface to generate a complete Koin module.
 *
 * @param moduleName The name of the generated Koin module
 * @param includes Other modules to include
 *
 * Example:
 * ```kotlin
 * @GenerateKoinModule(moduleName = "appModule")
 * object AppModuleSpec
 * ```
 *
 * Generated:
 * ```kotlin
 * val appModule = module {
 *     // All @Singleton, @Factory, @ViewModel annotated classes
 * }
 * ```
 */
@Target(AnnotationTarget.CLASS)
@Retention(AnnotationRetention.SOURCE)
annotation class GenerateKoinModule(
    val moduleName: String = "generatedModule",
    val includes: Array<String> = []
)

/**
 * Marks a class to be registered as a Singleton in Koin.
 *
 * @param binds Interface(s) this class implements and should be bound to
 * @param qualifier Optional qualifier name for named injection
 * @param createdAtStart Whether to create instance at Koin start
 *
 * Example:
 * ```kotlin
 * @Singleton(binds = [UserRepository::class])
 * class UserRepositoryImpl(
 *     private val api: UserApi,
 *     private val dao: UserDao
 * ) : UserRepository
 * ```
 *
 * Generated in Koin module:
 * ```kotlin
 * single<UserRepository> { UserRepositoryImpl(get(), get()) }
 * ```
 */
@Target(AnnotationTarget.CLASS)
@Retention(AnnotationRetention.SOURCE)
annotation class Singleton(
    val binds: Array<KClass<*>> = [],
    val qualifier: String = "",
    val createdAtStart: Boolean = false
)

/**
 * Marks a class to be registered as a Factory in Koin.
 * Creates a new instance each time it's requested.
 *
 * @param binds Interface(s) this class implements
 * @param qualifier Optional qualifier name
 *
 * Example:
 * ```kotlin
 * @Factory(binds = [GetUsersUseCase::class])
 * class GetUsersUseCaseImpl(
 *     private val repository: UserRepository
 * ) : GetUsersUseCase
 * ```
 */
@Target(AnnotationTarget.CLASS)
@Retention(AnnotationRetention.SOURCE)
annotation class Factory(
    val binds: Array<KClass<*>> = [],
    val qualifier: String = ""
)

/**
 * Marks a ViewModel class to be registered in Koin.
 *
 * @param qualifier Optional qualifier name
 *
 * Example:
 * ```kotlin
 * @InjectViewModel
 * class HomeViewModel(
 *     private val getUsersUseCase: GetUsersUseCase
 * ) : ViewModel()
 * ```
 *
 * Generated in Koin module:
 * ```kotlin
 * viewModel { HomeViewModel(get()) }
 * ```
 */
@Target(AnnotationTarget.CLASS)
@Retention(AnnotationRetention.SOURCE)
annotation class InjectViewModel(
    val qualifier: String = ""
)

/**
 * Marks a parameter to be injected with a specific qualifier.
 *
 * Example:
 * ```kotlin
 * class SomeClass(
 *     @Qualifier("io") private val ioDispatcher: CoroutineDispatcher,
 *     @Qualifier("main") private val mainDispatcher: CoroutineDispatcher
 * )
 * ```
 */
@Target(AnnotationTarget.VALUE_PARAMETER, AnnotationTarget.PROPERTY)
@Retention(AnnotationRetention.SOURCE)
annotation class Qualifier(val name: String)

/**
 * Marks a class/interface as providing multiple bindings.
 *
 * Example:
 * ```kotlin
 * @Provides
 * interface DispatcherProviders {
 *     @Singleton
 *     @Named("io")
 *     fun provideIoDispatcher(): CoroutineDispatcher = Dispatchers.IO
 *
 *     @Singleton
 *     @Named("main")
 *     fun provideMainDispatcher(): CoroutineDispatcher = Dispatchers.Main
 * }
 * ```
 */
@Target(AnnotationTarget.CLASS)
@Retention(AnnotationRetention.SOURCE)
annotation class Provides

/**
 * Gives a name to a provided dependency.
 */
@Target(AnnotationTarget.FUNCTION, AnnotationTarget.VALUE_PARAMETER)
@Retention(AnnotationRetention.SOURCE)
annotation class Named(val name: String)

/**
 * Marks a class to be scoped to a specific Koin scope.
 *
 * @param scopeId The scope identifier
 *
 * Example:
 * ```kotlin
 * @Scoped("userSession")
 * class UserSessionManager(...)
 * ```
 */
@Target(AnnotationTarget.CLASS)
@Retention(AnnotationRetention.SOURCE)
annotation class Scoped(val scopeId: String)

/**
 * Aggregates all annotated modules into a single list.
 * Use this on your Application class to get all generated modules.
 *
 * Example:
 * ```kotlin
 * @CollectModules
 * class MyApplication : Application() {
 *     override fun onCreate() {
 *         super.onCreate()
 *         startKoin {
 *             modules(generatedModules) // This list is generated
 *         }
 *     }
 * }
 * ```
 */
@Target(AnnotationTarget.CLASS)
@Retention(AnnotationRetention.SOURCE)
annotation class CollectModules

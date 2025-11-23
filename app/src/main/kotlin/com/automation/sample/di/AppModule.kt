package com.automation.sample.di

import androidx.room.Room
import com.automation.annotations.di.*
import com.automation.sample.data.local.AppDatabase
import com.automation.sample.data.local.UserDao
import com.automation.sample.data.remote.UserApi
import com.automation.sample.data.repository.UserRepositoryImpl
import com.automation.sample.domain.repository.UserRepository
import com.automation.sample.domain.usecase.GetUsersUseCase
import com.automation.sample.domain.usecase.GetUserByIdUseCase
import com.automation.sample.domain.usecase.ObserveUsersUseCase
import com.automation.sample.feature.users.mvi.UsersViewModel
import com.squareup.moshi.Moshi
import com.squareup.moshi.kotlin.reflect.KotlinJsonAdapterFactory
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import okhttp3.OkHttpClient
import okhttp3.logging.HttpLoggingInterceptor
import org.koin.android.ext.koin.androidContext
import org.koin.androidx.viewmodel.dsl.viewModel
import org.koin.core.qualifier.named
import org.koin.dsl.module
import retrofit2.Retrofit
import retrofit2.converter.moshi.MoshiConverterFactory
import java.util.concurrent.TimeUnit

/**
 * EXAMPLE 16: Koin Module Generation
 *
 * The @GenerateKoinModule annotation generates a Koin module file
 * that automatically includes all dependencies annotated with:
 * - @Singleton
 * - @Factory
 * - @InjectViewModel
 *
 * KSP will generate:
 * ```kotlin
 * val appModule = module {
 *     // Singletons
 *     single<UserRepository> { UserRepositoryImpl(get(), get()) }
 *
 *     // Factories
 *     factory { GetUsersUseCase(get(), get()) }
 *     factory { GetUserByIdUseCase(get(), get()) }
 *
 *     // ViewModels
 *     viewModel { UsersViewModel(get(), get()) }
 * }
 * ```
 *
 * With @CollectModules on Application class, you can use:
 * ```kotlin
 * startKoin {
 *     modules(generatedModules)
 * }
 * ```
 */
@GenerateKoinModule(moduleName = "appModule")
object AppModuleSpec

/**
 * Example of providing named/qualified dependencies
 */
@Provides
interface DispatcherProviders {
    @Singleton
    @Named("io")
    fun provideIoDispatcher(): CoroutineDispatcher = Dispatchers.IO

    @Singleton
    @Named("main")
    fun provideMainDispatcher(): CoroutineDispatcher = Dispatchers.Main

    @Singleton
    @Named("default")
    fun provideDefaultDispatcher(): CoroutineDispatcher = Dispatchers.Default
}

// Manual Koin module implementation for demonstration
val appModule = module {
    // Dispatchers
    single(named("io")) { Dispatchers.IO }
    single(named("main")) { Dispatchers.Main }
    single(named("default")) { Dispatchers.Default }

    // Network
    single { provideOkHttpClient() }
    single { provideMoshi() }
    single { provideRetrofit(get(), get()) }
    single { provideUserApi(get()) }

    // Database
    single { provideDatabase(androidContext()) }
    single { provideUserDao(get()) }

    // Repository
    single<UserRepository> { UserRepositoryImpl(get(), get()) }

    // Use Cases
    factory { GetUsersUseCase(get(), get(named("io"))) }
    factory { GetUserByIdUseCase(get(), get(named("io"))) }
    factory { ObserveUsersUseCase(get()) }

    // ViewModels
    viewModel { UsersViewModel(get(), get()) }
}

// Provider functions

private fun provideOkHttpClient(): OkHttpClient {
    return OkHttpClient.Builder()
        .connectTimeout(30, TimeUnit.SECONDS)
        .readTimeout(30, TimeUnit.SECONDS)
        .writeTimeout(30, TimeUnit.SECONDS)
        .addInterceptor(HttpLoggingInterceptor().apply {
            level = HttpLoggingInterceptor.Level.BODY
        })
        .build()
}

private fun provideMoshi(): Moshi {
    return Moshi.Builder()
        .add(KotlinJsonAdapterFactory())
        .build()
}

private fun provideRetrofit(okHttpClient: OkHttpClient, moshi: Moshi): Retrofit {
    return Retrofit.Builder()
        .baseUrl("https://api.example.com/")
        .client(okHttpClient)
        .addConverterFactory(MoshiConverterFactory.create(moshi))
        .build()
}

private fun provideUserApi(retrofit: Retrofit): UserApi {
    return retrofit.create(UserApi::class.java)
}

private fun provideDatabase(context: android.content.Context): AppDatabase {
    return Room.databaseBuilder(
        context,
        AppDatabase::class.java,
        "app_database"
    ).build()
}

private fun provideUserDao(database: AppDatabase): UserDao {
    return database.userDao()
}

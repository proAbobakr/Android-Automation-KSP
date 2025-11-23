# Android Automation KSP

A comprehensive KSP (Kotlin Symbol Processing) library for Android development that automates boilerplate code generation for Clean Architecture patterns.

## Table of Contents

- [What is KSP?](#what-is-ksp)
- [Project Structure](#project-structure)
- [Features](#features)
- [Getting Started](#getting-started)
- [Annotations Reference](#annotations-reference)
  - [MVI Architecture](#mvi-architecture)
  - [Domain Layer](#domain-layer)
  - [Data Layer](#data-layer)
  - [Compose UI](#compose-ui)
  - [Dependency Injection](#dependency-injection-koin)
- [How KSP Works](#how-ksp-works)
- [Examples](#examples)

---

## What is KSP?

**KSP (Kotlin Symbol Processing)** is a compiler plugin that allows you to analyze Kotlin code at compile time and generate new source files. Think of it as a modern replacement for annotation processors (kapt) with these advantages:

| Feature | KSP | KAPT |
|---------|-----|------|
| Speed | 2-3x faster | Slower |
| Kotlin Native | Full support | Limited |
| Incremental | Yes | Partial |
| Memory | Less usage | More usage |
| Multiplatform | Yes | No |

### How KSP Works

```
┌─────────────────────────────────────────────────────────────────┐
│                    KSP Processing Flow                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1. ANNOTATION PHASE                                            │
│     ┌──────────────┐                                           │
│     │ Your Code    │  @GenerateMVI, @GenerateUseCase, etc.     │
│     │ with         │                                           │
│     │ Annotations  │                                           │
│     └──────┬───────┘                                           │
│            │                                                    │
│  2. SYMBOL RESOLUTION                                           │
│            ▼                                                    │
│     ┌──────────────┐                                           │
│     │   Resolver   │  Reads symbols, types, annotations        │
│     └──────┬───────┘                                           │
│            │                                                    │
│  3. CODE GENERATION                                             │
│            ▼                                                    │
│     ┌──────────────┐                                           │
│     │  Processor   │  Analyzes symbols, generates code         │
│     │  + KotlinPoet│  using KotlinPoet                         │
│     └──────┬───────┘                                           │
│            │                                                    │
│  4. OUTPUT                                                      │
│            ▼                                                    │
│     ┌──────────────┐                                           │
│     │  Generated   │  State, Intent, Effect, ViewModel,        │
│     │  Kotlin Files│  UseCase, Repository, etc.                │
│     └──────────────┘                                           │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
Android-Automation-KSP/
├── annotations/              # Annotation definitions
│   └── src/main/kotlin/
│       └── com/automation/annotations/
│           ├── mvi/          # MVI annotations (@GenerateMVI, @Intent, etc.)
│           ├── usecase/      # UseCase annotations (@GenerateUseCase)
│           ├── repository/   # Repository annotations (@GenerateRepository)
│           ├── data/         # Data layer annotations (@GenerateDto, @GenerateDao)
│           ├── compose/      # Compose annotations (@GenerateScreen)
│           ├── domain/       # Domain annotations (@GenerateEntity, @GenerateMapper)
│           └── di/           # DI annotations (@Singleton, @Factory, @InjectViewModel)
│
├── ksp-processor/            # KSP processors
│   └── src/main/kotlin/
│       └── com/automation/processor/
│           ├── AutomationProcessor.kt
│           └── generators/
│               ├── MVIGenerator.kt
│               ├── UseCaseGenerator.kt
│               ├── RepositoryGenerator.kt
│               ├── DataLayerGenerator.kt
│               ├── ComposeGenerator.kt
│               ├── KoinGenerator.kt
│               └── DomainGenerator.kt
│
└── app/                      # Sample application
    └── src/main/kotlin/
        └── com/automation/sample/
            ├── domain/       # Domain layer examples
            ├── data/         # Data layer examples
            ├── feature/      # Feature modules with MVI
            └── di/           # Koin modules
```

---

## Features

### 1. MVI Architecture Generation
- State data class
- Intent sealed interface
- Effect sealed interface
- Base ViewModel with state management

### 2. Use Case Generation
- Suspend use cases with invoke operator
- Flow use cases for reactive data
- Automatic dispatcher injection

### 3. Repository Pattern
- Repository interface generation
- Implementation with caching strategies
- Data source coordination

### 4. Data Layer
- DTO with Moshi annotations
- Room entities with mappers
- DAO interface generation

### 5. Compose UI
- Screen generation with navigation
- Component generation
- Preview functions

### 6. Dependency Injection
- Koin module generation
- Singleton/Factory registration
- ViewModel injection
- Qualifier support

---

## Getting Started

### 1. Add Dependencies

In your root `build.gradle.kts`:

```kotlin
plugins {
    id("com.google.devtools.ksp") version "2.0.0-1.0.21" apply false
}
```

In your module `build.gradle.kts`:

```kotlin
plugins {
    id("com.google.devtools.ksp")
}

dependencies {
    implementation(project(":annotations"))
    ksp(project(":ksp-processor"))
}
```

### 2. Use Annotations

```kotlin
// Define your MVI contract
@GenerateMVI(stateName = "HomeState", generateEffects = true)
interface HomeContract {
    @StateProperty(defaultValue = "false")
    val isLoading: Boolean

    @StateProperty(defaultValue = "emptyList()")
    val items: List<Item>

    @Intent
    fun loadItems()

    @Effect
    fun showError(message: String)
}
```

### 3. Build

```bash
./gradlew build
```

Generated files will be in `build/generated/ksp/`.

---

## Annotations Reference

### MVI Architecture

#### @GenerateMVI
Generates complete MVI components from a contract interface.

```kotlin
@GenerateMVI(
    stateName = "HomeState",    // Name for State class
    generateEffects = true       // Generate Effects sealed class
)
interface HomeContract {
    @StateProperty(defaultValue = "false")
    val isLoading: Boolean

    @StateProperty(defaultValue = "null")
    val error: String?

    @Intent
    fun loadData()

    @Intent
    fun refreshData()

    @Effect
    fun navigateToDetail(id: String)
}
```

**Generates:**
- `HomeState` - Data class with all state properties
- `HomeIntent` - Sealed interface with all intents
- `HomeEffect` - Sealed interface with all effects
- `HomeViewModel` - Abstract ViewModel with MVI pattern

---

### Domain Layer

#### @GenerateEntity
Creates domain entity data classes.

```kotlin
@GenerateEntity(name = "User")
interface UserSpec {
    @EntityProperty val id: String
    @EntityProperty val name: String
    @EntityProperty(nullable = true) val avatarUrl: String?
}
```

#### @GenerateValueObject
Creates value objects with validation.

```kotlin
@GenerateValueObject(name = "Email")
interface EmailSpec {
    @ValueProperty
    @Validation(
        pattern = "^[A-Za-z0-9+_.-]+@(.+)$",
        message = "Invalid email format"
    )
    val value: String
}
```

#### @GenerateUseCase
Creates use case classes with coroutine support.

```kotlin
@GenerateUseCase(
    name = "GetUsers",
    repositoryClass = UserRepository::class,
    dispatcher = DispatcherType.IO
)
interface GetUsersUseCaseSpec {
    @UseCaseInput val page: Int
    @UseCaseInput val pageSize: Int
    @UseCaseOutput val result: List<User>
}
```

#### @GenerateMapper
Creates mapper objects between types.

```kotlin
@GenerateMapper(
    fromClass = UserDto::class,
    toClass = User::class,
    name = "UserDto"
)
@MapField(from = "userId", to = "id")
@MapField(from = "userName", to = "name")
interface UserDtoMapperSpec
```

---

### Data Layer

#### @GenerateDto
Creates DTOs with Moshi annotations and mappers.

```kotlin
@GenerateDto(entityClass = User::class, name = "User")
data class UserDtoSpec(
    @DtoField(mappedTo = "id", jsonName = "user_id")
    val userId: String,

    @DtoField(mappedTo = "name", jsonName = "user_name")
    val userName: String
)
```

#### @GenerateRoomEntity
Creates Room entities with proper annotations.

```kotlin
@GenerateRoomEntity(tableName = "users", entityClass = User::class)
data class UserEntitySpec(
    @EntityField(isPrimaryKey = true) val id: String,
    @EntityField(indexed = true) val email: String,
    @EntityField(columnName = "avatar_url") val avatarUrl: String?
)
```

#### @GenerateRepository
Creates repository interface and implementation with caching.

```kotlin
@GenerateRepository(
    name = "User",
    remoteDataSource = UserApi::class,
    localDataSource = UserDao::class
)
interface UserRepositorySpec {
    @RepositoryMethod(cacheStrategy = CacheStrategy.NETWORK_FIRST)
    suspend fun getUsers(): List<User>

    @RepositoryMethod(cacheStrategy = CacheStrategy.CACHE_FIRST)
    suspend fun getUserById(id: String): User?
}
```

---

### Compose UI

#### @GenerateScreen
Creates Compose screens with navigation integration.

```kotlin
@GenerateScreen(
    route = "home",
    viewModelClass = HomeViewModel::class,
    generatePreview = true
)
interface HomeScreenSpec {
    @ScreenContent
    fun Content(
        state: HomeState,
        onIntent: (HomeIntent) -> Unit
    )
}
```

#### @GenerateNavGraph
Creates navigation graphs.

```kotlin
@GenerateNavGraph(
    startDestination = "home",
    name = "Main"
)
interface MainNavGraphSpec {
    @NavDestination val home: HomeScreenSpec
    @NavDestination val profile: ProfileScreenSpec
}
```

---

### Dependency Injection (Koin)

#### @Singleton
Registers a class as a singleton in Koin.

```kotlin
@Singleton(binds = [UserRepository::class])
class UserRepositoryImpl(...) : UserRepository
```

#### @Factory
Registers a class as a factory (new instance each time).

```kotlin
@Factory(binds = [GetUsersUseCase::class])
class GetUsersUseCaseImpl(...) : GetUsersUseCase
```

#### @InjectViewModel
Registers a ViewModel with Koin.

```kotlin
@InjectViewModel
class HomeViewModel(...) : ViewModel()
```

#### @GenerateKoinModule
Generates a Koin module aggregating all annotated dependencies.

```kotlin
@GenerateKoinModule(moduleName = "appModule")
object AppModuleSpec

// Use with @CollectModules on Application class
@CollectModules
class MyApplication : Application() {
    override fun onCreate() {
        startKoin {
            modules(generatedModules) // Auto-generated list
        }
    }
}
```

---

## How KSP Works

### 1. Processor Provider
The entry point for KSP. Registered via `META-INF/services/`:

```kotlin
class AutomationProcessorProvider : SymbolProcessorProvider {
    override fun create(environment: SymbolProcessorEnvironment): SymbolProcessor {
        return AutomationProcessor(
            codeGenerator = environment.codeGenerator,
            logger = environment.logger
        )
    }
}
```

### 2. Symbol Processor
Processes symbols and delegates to generators:

```kotlin
class AutomationProcessor(...) : SymbolProcessor {
    override fun process(resolver: Resolver): List<KSAnnotated> {
        // Find symbols with our annotations
        val symbols = resolver.getSymbolsWithAnnotation(GenerateMVI::class.qualifiedName!!)

        // Process each symbol
        symbols.forEach { symbol ->
            generateCode(symbol)
        }

        // Return deferred symbols for next round
        return deferredSymbols
    }
}
```

### 3. Code Generation with KotlinPoet
KotlinPoet creates type-safe Kotlin source code:

```kotlin
val classBuilder = TypeSpec.classBuilder("HomeState")
    .addModifiers(KModifier.DATA)
    .primaryConstructor(
        FunSpec.constructorBuilder()
            .addParameter("isLoading", Boolean::class)
            .build()
    )
    .addProperty(
        PropertySpec.builder("isLoading", Boolean::class)
            .initializer("isLoading")
            .build()
    )
    .build()

FileSpec.builder("com.example", "HomeState")
    .addType(classBuilder)
    .build()
    .writeTo(codeGenerator, Dependencies.ALL_FILES)
```

---

## Examples

See the `app/` module for complete examples:

- **Domain Layer**: `app/src/main/kotlin/com/automation/sample/domain/`
- **Data Layer**: `app/src/main/kotlin/com/automation/sample/data/`
- **MVI Feature**: `app/src/main/kotlin/com/automation/sample/feature/users/`
- **DI Module**: `app/src/main/kotlin/com/automation/sample/di/`

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                      Presentation Layer                         │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐        │
│  │   Screen    │    │  ViewModel  │    │   State/    │        │
│  │  (Compose)  │◄───│    (MVI)    │───►│Intent/Effect│        │
│  └─────────────┘    └──────┬──────┘    └─────────────┘        │
└────────────────────────────┼────────────────────────────────────┘
                             │
┌────────────────────────────┼────────────────────────────────────┐
│                      Domain Layer                               │
│                            │                                    │
│  ┌─────────────┐    ┌──────▼──────┐    ┌─────────────┐        │
│  │   Entity    │◄───│   UseCase   │───►│ Repository  │        │
│  │  (Model)    │    │             │    │ (Interface) │        │
│  └─────────────┘    └─────────────┘    └──────┬──────┘        │
└────────────────────────────────────────────────┼────────────────┘
                                                 │
┌────────────────────────────────────────────────┼────────────────┐
│                       Data Layer                │               │
│                                                 │               │
│  ┌─────────────┐    ┌──────▼──────┐    ┌──────▼──────┐        │
│  │     DTO     │◄───│  Repository │───►│   Entity    │        │
│  │   (Remote)  │    │   (Impl)    │    │   (Local)   │        │
│  └──────┬──────┘    └─────────────┘    └──────┬──────┘        │
│         │                                      │               │
│  ┌──────▼──────┐                        ┌──────▼──────┐        │
│  │     API     │                        │     DAO     │        │
│  │  (Retrofit) │                        │   (Room)    │        │
│  └─────────────┘                        └─────────────┘        │
└─────────────────────────────────────────────────────────────────┘
```

---

## License

This project is licensed under the MIT License.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

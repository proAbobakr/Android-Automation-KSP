package com.automation.annotations.data

import kotlin.reflect.KClass

/**
 * KSP Annotation: Generates Retrofit API interface from specification.
 *
 * @param baseUrl The base URL for the API (used in generated Koin module)
 * @param name The API name (without "Api" suffix)
 *
 * Example:
 * ```kotlin
 * @GenerateApi(name = "User", baseUrl = "https://api.example.com/")
 * interface UserApiSpec {
 *     @GET("users")
 *     @ApiMethod
 *     suspend fun getUsers(@Query page: Int, @Query pageSize: Int): List<UserDto>
 *
 *     @GET("users/{id}")
 *     @ApiMethod
 *     suspend fun getUserById(@Path id: String): UserDto
 *
 *     @POST("users")
 *     @ApiMethod
 *     suspend fun createUser(@Body user: CreateUserRequest): UserDto
 * }
 * ```
 */
@Target(AnnotationTarget.CLASS)
@Retention(AnnotationRetention.SOURCE)
annotation class GenerateApi(
    val name: String = "",
    val baseUrl: String = ""
)

/**
 * Marks a function as an API method.
 */
@Target(AnnotationTarget.FUNCTION)
@Retention(AnnotationRetention.SOURCE)
annotation class ApiMethod

/**
 * KSP Annotation: Generates a DTO (Data Transfer Object) with mapper to domain entity.
 *
 * @param entityClass The domain entity class to map to/from
 * @param name The DTO name (without "Dto" suffix)
 *
 * Example:
 * ```kotlin
 * @GenerateDto(entityClass = User::class, name = "User")
 * data class UserDtoSpec(
 *     @DtoField(mappedTo = "id")
 *     val userId: String,
 *
 *     @DtoField(mappedTo = "name")
 *     val userName: String,
 *
 *     @DtoField(mappedTo = "email")
 *     val userEmail: String,
 *
 *     @DtoField(mappedTo = "createdAt", transformer = "DateTransformer")
 *     val createdAtTimestamp: Long
 * )
 * ```
 *
 * Generated:
 * ```kotlin
 * @JsonClass(generateAdapter = true)
 * data class UserDto(
 *     @Json(name = "userId") val userId: String,
 *     @Json(name = "userName") val userName: String,
 *     @Json(name = "userEmail") val userEmail: String,
 *     @Json(name = "createdAtTimestamp") val createdAtTimestamp: Long
 * ) {
 *     fun toDomain(): User = User(
 *         id = userId,
 *         name = userName,
 *         email = userEmail,
 *         createdAt = DateTransformer.transform(createdAtTimestamp)
 *     )
 *
 *     companion object {
 *         fun fromDomain(entity: User): UserDto = UserDto(
 *             userId = entity.id,
 *             userName = entity.name,
 *             userEmail = entity.email,
 *             createdAtTimestamp = DateTransformer.reverseTransform(entity.createdAt)
 *         )
 *     }
 * }
 * ```
 */
@Target(AnnotationTarget.CLASS)
@Retention(AnnotationRetention.SOURCE)
annotation class GenerateDto(
    val entityClass: KClass<*>,
    val name: String = ""
)

/**
 * Marks a field in DTO specification with mapping information.
 *
 * @param mappedTo The name of the corresponding field in the domain entity
 * @param transformer Optional transformer class name for type conversion
 * @param jsonName Custom JSON field name (if different from property name)
 */
@Target(AnnotationTarget.PROPERTY, AnnotationTarget.VALUE_PARAMETER)
@Retention(AnnotationRetention.SOURCE)
annotation class DtoField(
    val mappedTo: String = "",
    val transformer: String = "",
    val jsonName: String = ""
)

/**
 * KSP Annotation: Generates Room Entity from specification.
 *
 * @param tableName The database table name
 * @param entityClass The domain entity class to map to/from
 *
 * Example:
 * ```kotlin
 * @GenerateRoomEntity(tableName = "users", entityClass = User::class)
 * data class UserEntitySpec(
 *     @EntityField(isPrimaryKey = true)
 *     val id: String,
 *
 *     @EntityField
 *     val name: String,
 *
 *     @EntityField(columnName = "email_address")
 *     val email: String,
 *
 *     @EntityField(indexed = true)
 *     val createdAt: Long
 * )
 * ```
 */
@Target(AnnotationTarget.CLASS)
@Retention(AnnotationRetention.SOURCE)
annotation class GenerateRoomEntity(
    val tableName: String,
    val entityClass: KClass<*>
)

/**
 * Marks a field in Room entity specification.
 *
 * @param columnName Custom column name (if different from property name)
 * @param isPrimaryKey Whether this field is the primary key
 * @param autoGenerate Whether to auto-generate the primary key
 * @param indexed Whether to create an index on this column
 * @param nullable Whether this field is nullable
 */
@Target(AnnotationTarget.PROPERTY, AnnotationTarget.VALUE_PARAMETER)
@Retention(AnnotationRetention.SOURCE)
annotation class EntityField(
    val columnName: String = "",
    val isPrimaryKey: Boolean = false,
    val autoGenerate: Boolean = false,
    val indexed: Boolean = false,
    val nullable: Boolean = false
)

/**
 * KSP Annotation: Generates Room DAO from specification.
 *
 * @param entityClass The Room entity class this DAO operates on
 * @param name The DAO name (without "Dao" suffix)
 *
 * Example:
 * ```kotlin
 * @GenerateDao(entityClass = UserEntity::class, name = "User")
 * interface UserDaoSpec {
 *     @DaoQuery("SELECT * FROM users")
 *     suspend fun getAll(): List<UserEntity>
 *
 *     @DaoQuery("SELECT * FROM users WHERE id = :id")
 *     suspend fun getById(id: String): UserEntity?
 *
 *     @DaoInsert(onConflict = OnConflictStrategy.REPLACE)
 *     suspend fun insert(user: UserEntity)
 *
 *     @DaoDelete
 *     suspend fun delete(user: UserEntity)
 * }
 * ```
 */
@Target(AnnotationTarget.CLASS)
@Retention(AnnotationRetention.SOURCE)
annotation class GenerateDao(
    val entityClass: KClass<*>,
    val name: String = ""
)

@Target(AnnotationTarget.FUNCTION)
@Retention(AnnotationRetention.SOURCE)
annotation class DaoQuery(val value: String)

@Target(AnnotationTarget.FUNCTION)
@Retention(AnnotationRetention.SOURCE)
annotation class DaoInsert(val onConflict: OnConflictStrategy = OnConflictStrategy.ABORT)

@Target(AnnotationTarget.FUNCTION)
@Retention(AnnotationRetention.SOURCE)
annotation class DaoUpdate(val onConflict: OnConflictStrategy = OnConflictStrategy.ABORT)

@Target(AnnotationTarget.FUNCTION)
@Retention(AnnotationRetention.SOURCE)
annotation class DaoDelete

enum class OnConflictStrategy {
    ABORT,
    REPLACE,
    IGNORE
}

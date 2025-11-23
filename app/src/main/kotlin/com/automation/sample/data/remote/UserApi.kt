package com.automation.sample.data.remote

import com.automation.annotations.data.ApiMethod
import com.automation.annotations.data.GenerateApi
import com.automation.sample.data.remote.dto.UserDto
import retrofit2.http.*

/**
 * EXAMPLE 7: API Interface
 *
 * The @GenerateApi annotation can generate Retrofit interfaces.
 * This example shows the manual version with Retrofit annotations.
 */
@GenerateApi(name = "User", baseUrl = "https://api.example.com/")
interface UserApi {

    @GET("users")
    @ApiMethod
    suspend fun getUsers(
        @Query("page") page: Int,
        @Query("pageSize") pageSize: Int
    ): List<UserDto>

    @GET("users/{id}")
    @ApiMethod
    suspend fun getUserById(@Path("id") id: String): UserDto

    @POST("users")
    @ApiMethod
    suspend fun createUser(@Body user: UserDto): UserDto

    @PUT("users/{id}")
    @ApiMethod
    suspend fun updateUser(
        @Path("id") id: String,
        @Body user: UserDto
    ): UserDto

    @DELETE("users/{id}")
    @ApiMethod
    suspend fun deleteUser(@Path("id") id: String)
}
